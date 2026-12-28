-- Optional Linux integration. Load explicitly with the animender-auto profile.
local utils = require "mp.utils"
-- Auto needs one complete set. Verify once when mpv starts, including
-- the original build so users can update Lua before replacing the GLSL.
local approved = {
    fast = {name="Fast-x1",
        ["b5ab9de76ffe9e841efeee86b97b20278d78a181a49e9b6553cdec87cffa257c"]="v1.0.1",
        ["ee92fca44312d41a3f87370a4a75220dd504b5f315fde46c2347d1e104ce4684"]="fixed-v1.0.1",
        ["bc1c592723d116217d8350a4950b61411a0d0980acf11fb03e1581fc6044b22b"]="legacy-aad9a21",
    },
    fast2 = {name="Fast-x2",
        ["5af7cbea591da2efd4d59ba7830ed2ce19e2edb5a86ee92e3352346e65c88875"]="v1.0.1",
        ["8c89763c0d8d2776e8fa17dfa517ab7f0212e1813a2b97ce98366a4b6edb7c51"]="fixed-v1.0.1",
        ["160fab8875af38ce628405020b97f96e1eb84585f867ad2b2bccc7d645ca0ee4"]="v1.0.0",
        ["8220161c4f42f4672949cf5d62be162544867c6b966110ff07eec957973c6419"]="legacy-aad9a21",
    },
    sr = {name="Quality-x2",
        ["69a4701ddb1f5e959566fe144fb2a6aeb47ebfb7f8d7190c1a8f1a49d41bed34"]="v1.0.1",
        ["cb8e1dfb625e7b6b1232b37bdf7c0e0036b4dea4e114eaeb70df9f4b965b21a5"]="fixed-v1.0.1",
        ["305edf283e46708ff0b7c677f945f6eac96330b16c1d31d8164f5df2edc85494"]="v1.0.0",
        ["e99c7c043efbe0e3dfba71d7f1fd8d4b6c0331d409a3190a399191641e4da2ec"]="legacy-aad9a21",
    },
}

local function verify_set()
    local paths, edition, restore = {}
    for key, model in pairs(approved) do
        local file = "AniMender-" .. model.name .. ".glsl"
        local path = mp.find_config_file("shaders/" .. file)
        local result = path and mp.command_native({
            name="subprocess", playback_only=false, capture_stdout=true,
            args={"sha256sum", "--", path}
        })
        local hash = result and result.status == 0 and (result.stdout or ""):sub(1,64)
        local version = hash and model[hash]
        if not version then
            return nil, "Missing or unverified " .. file
        end
        -- Fast x1 is byte-identical in v1.0.0 and the first v1.0.1 build. Resolve that
        -- shared file against the edition of the two upscalers below.
        if key == "fast" then
            restore = version
        elseif edition and edition ~= version then
            return nil, "Mixed AniMender shader sets"
        else
            edition = version
        end
        paths[key] = path
    end
    if restore ~= edition and not (restore == "fixed-v1.0.1" and edition == "v1.0.0") then
        return nil, "Mixed AniMender shader sets"
    end
    return paths, edition
end

local paths, edition = verify_set()
if not paths then
    local message = edition .. ". Install all three matching shaders and restart mpv."
    mp.msg.warn(message)
    mp.register_event("file-loaded", function() mp.osd_message("Auto off · " .. message, 5) end)
    return
end
mp.msg.info("AniMender shader set " .. edition)
local names = {off="mpv", fast="Fast ×1", fast2="Fast ×2", sr="Quality ×2"}
local source, active, mode, loaded, confirmed, hdr
local function valid(value)
    return value and value ~= "" and value ~= "unknown" and value ~= "unspecified"
end

-- ffprobe uses separate tags for the transfer function, YUV matrix and
-- primaries. BT.2020 can carry either SDR or HDR. Only accept known SDR
-- transfers and leave incomplete metadata to explicit per-file confirmation.
local supported = {
    color_transfer = {
        bt709=true, smpte170m=true, smpte240m=true, gamma22=true, gamma28=true,
        ["iec61966-2-1"]=true, ["bt2020-10"]=true, ["bt2020-12"]=true,
    },
    color_space = {
        bt709=true, bt470bg=true, smpte170m=true, smpte240m=true,
        bt2020nc=true, bt2020c=true,
    },
    color_primaries = {
        bt709=true, bt470bg=true, bt470m=true, smpte170m=true, smpte240m=true,
        bt2020=true, smpte431=true, smpte432=true,
    },
}

-- Older bundles must retain the input restrictions baked into their GLSL.
local function supported_size(w, h)
    if type(w) ~= "number" or type(h) ~= "number" or w <= 0 or h < 360 then
        return false
    end
    if edition == "v1.0.1" then return true end
    if edition == "fixed-v1.0.1" then
        return w*9 == h*16 and (h == 360 or h == 540 or h == 720 or h == 1080)
    end
    return w == 1920 and h == 1080
end

local function classify()
    local path=mp.get_property("path")
    if not path or not utils.file_info(path) then return "unsupported" end
    local stream=mp.command_native({
        name="subprocess", playback_only=false, capture_stdout=true,
        args={"ffprobe","-v","error","-select_streams","v:0","-show_entries",
              "stream=pix_fmt,color_space,color_primaries,color_transfer:stream_side_data=side_data_type,rotation",
              "-of","json","-i",path}
    })
    if not stream or stream.status~=0 then return "unsupported" end
    local doc=utils.parse_json(stream.stdout)
    local s=doc and doc.streams and doc.streams[1]
    -- ffprobe describes the first picture. Check live dimensions in update()
    -- so an adaptive stream can cross the minimum height in either direction.
    if not s or (s.pix_fmt~="yuv420p" and s.pix_fmt~="yuv420p10le") then
        return "unsupported"
    end
    for _,d in ipairs(s.side_data_list or {}) do
        local tag=(d.side_data_type or ""):lower()
        if (d.rotation and d.rotation~=0) or tag:find("dovi") or tag:find("hdr") or
           tag:find("dolby vision") or tag:find("mastering") or tag:find("content light") then
            return "unsupported"
        end
    end
    local missing=false
    for key,allowed in pairs(supported) do
        if not valid(s[key]) then missing=true
        elseif not allowed[s[key]] then return "unsupported" end
    end
    return missing and "untagged" or "sdr"
end

local function apply(target)
    local current = mp.get_property_native("glsl-shaders") or {}
    -- Other profiles or scripts may already own the shader list. Leave it intact.
    if #current > 0 and (#current ~= 1 or current[1] ~= paths[active]) then
        active = "external"
        return
    end
    if active == target and (target == "off" or #current == 1) then return end
    if mp.set_property_native("glsl-shaders",target=="off" and {} or {paths[target]}) then
        active = target
        mp.msg.info("AniMender mode "..names[target])
    else
        mp.msg.warn("Unable to switch shaders")
    end
end

-- Check both sides of the filter chain, including changes during playback.
-- Never let F7 override an HDR signal from the decoder or output.
local function is_hdr(params)
    return params and (params.gamma=="pq" or params.gamma=="hlg" or
                       (tonumber(params["sig-peak"]) or 0)>1 or
                       (tonumber(params["max-cll"]) or 0)>0 or
                       (tonumber(params["max-fall"]) or 0)>0)
end

local function update()
    if not loaded then return end
    local d=mp.get_property_native("osd-dimensions")
    local v=mp.get_property_native("video-out-params")
    hdr=is_hdr(v) or is_hdr(mp.get_property_native("video-params"))
    local allow=source=="sdr" or (source=="untagged" and confirmed)
    if not allow or mode=="off" or not v or not supported_size(v.w, v.h) or
       mp.get_property_number("vid")~=1 or hdr then
        apply("off")
        return
    end
    -- Match the GLSL gates using the active output picture. Exclude the player's black bars.
    local upscale = d and (d.w - d.ml - d.mr) * 10 >= v.w * 13 and
                    (d.h - d.mt - d.mb) * 10 >= v.h * 13
    if upscale and mode=="quality" then
        apply("sr")
    elseif upscale and mode~="fast" then
        apply("fast2")
    else
        apply("fast")
    end
end

local function status()
    if active=="external" then
        mp.osd_message("AniMender inactive · Existing shader list",3)
    elseif hdr then
        mp.osd_message("AniMender off · HDR video",3)
    elseif source=="untagged" and not confirmed then
        mp.osd_message("AniMender off · Incomplete color tags · F7 only for known SDR",4)
    else
        local requested = mode=="quality" and "Quality requested" or
                          mode=="fast" and "Fast ×1 requested" or mode
        mp.osd_message("AniMender · "..names[active or "off"].." · "..requested,2)
    end
end

mp.register_event("start-file",function()
    loaded=false
    mode="auto"
    source="unsupported"
    confirmed=false
    hdr=false
    apply("off")
end)
mp.register_event("file-loaded",function()
    source=classify()
    loaded=true
    update()
    mp.add_timeout(0.6,status)
end)
mp.register_event("end-file",function() loaded=false; apply("off") end)
for _,p in ipairs({"osd-dimensions","video-params","video-out-params","vid"}) do
    mp.observe_property(p,"native",update)
end
mp.add_key_binding("F6","quality",function()
    mode=mode=="quality" and "auto" or "quality"
    update()
    status()
end)
mp.add_key_binding("F7","confirm-sdr",function()
    if source=="untagged" and not hdr then confirmed=not confirmed end
    update()
    status()
end)
mp.add_key_binding("F8","fast",function()
    mode=mode=="fast" and "auto" or "fast"
    update()
    status()
end)
mp.add_key_binding("F9","bypass",function()
    mode=mode=="off" and "auto" or "off"
    update()
    status()
end)
