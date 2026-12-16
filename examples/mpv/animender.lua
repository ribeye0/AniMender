-- Optional Linux integration. Load explicitly with the animender-auto profile.
local utils = require "mp.utils"
-- Auto needs one complete set. Verify once when mpv starts, including
-- the original build so users can update Lua before replacing the GLSL.
local approved = {
    fast = {name="Fast-x1",
        ["ee92fca44312d41a3f87370a4a75220dd504b5f315fde46c2347d1e104ce4684"]="v1.0.0",
        ["bc1c592723d116217d8350a4950b61411a0d0980acf11fb03e1581fc6044b22b"]="legacy-aad9a21",
    },
    fast2 = {name="Fast-x2",
        ["160fab8875af38ce628405020b97f96e1eb84585f867ad2b2bccc7d645ca0ee4"]="v1.0.0",
        ["8220161c4f42f4672949cf5d62be162544867c6b966110ff07eec957973c6419"]="legacy-aad9a21",
    },
    sr = {name="Quality-x2",
        ["305edf283e46708ff0b7c677f945f6eac96330b16c1d31d8164f5df2edc85494"]="v1.0.0",
        ["e99c7c043efbe0e3dfba71d7f1fd8d4b6c0331d409a3190a399191641e4da2ec"]="legacy-aad9a21",
    },
}

local function verify_set()
    local paths, edition = {}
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
        elseif edition and edition ~= version then
            return nil, "Mixed AniMender shader sets"
        end
        paths[key], edition = path, version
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
local source, active, mode, loaded, confirmed
local function valid(value)
    return value and value ~= "" and value ~= "unknown" and value ~= "unspecified"
end

local function classify()
    local path=mp.get_property("path")
    if not path or not utils.file_info(path) then return "unsupported" end
    local stream=mp.command_native({
        name="subprocess", playback_only=false, capture_stdout=true,
        args={"ffprobe","-v","error","-select_streams","v:0","-show_entries",
              "stream=width,height,pix_fmt,color_space,color_primaries,color_transfer,sample_aspect_ratio:stream_side_data=side_data_type,rotation",
              "-of","json","-i",path}
    })
    if not stream or stream.status~=0 then return "unsupported" end
    local doc=utils.parse_json(stream.stdout)
    local s=doc and doc.streams and doc.streams[1]
    if not s or s.width~=1920 or s.height~=1080 or
       (s.pix_fmt~="yuv420p" and s.pix_fmt~="yuv420p10le") or
       (valid(s.sample_aspect_ratio) and s.sample_aspect_ratio~="1:1") then
        return "unsupported"
    end
    for _,d in ipairs(s.side_data_list or {}) do
        local tag=(d.side_data_type or ""):lower()
        if (d.rotation and d.rotation~=0) or tag:find("dovi") or tag:find("hdr") or
           tag:find("mastering") or tag:find("content light") then return "unsupported" end
    end
    local missing=false
    for _,key in ipairs({"color_transfer","color_space","color_primaries"}) do
        if not valid(s[key]) then missing=true
        elseif s[key]~="bt709" then return "unsupported" end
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

local function update()
    if not loaded then return end
    local d=mp.get_property_native("osd-dimensions")
    local v=mp.get_property_native("video-out-params")
    local allow=source=="sdr" or (source=="untagged" and confirmed)
    if not allow or mode=="off" or not v or v.w~=1920 or v.h~=1080 or
       mp.get_property_number("vid")~=1 or v.gamma=="pq" or v.gamma=="hlg" or
       v.primaries=="bt.2020" then
        apply("off")
        return
    end
    -- Match the GLSL gates for 1920x1080. Exclude the player's black bars.
    local upscale = d and d.w - d.ml - d.mr >= 2496 and d.h - d.mt - d.mb >= 1404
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
    elseif source=="untagged" and not confirmed then
        mp.osd_message("AniMender off · Untagged video · F7 only for known BT.709 SDR",4)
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
    apply("off")
end)
mp.register_event("file-loaded",function()
    source=classify()
    loaded=true
    update()
    mp.add_timeout(0.6,status)
end)
mp.register_event("end-file",function() loaded=false; apply("off") end)
for _,p in ipairs({"osd-dimensions","video-out-params","vid"}) do
    mp.observe_property(p,"native",update)
end
mp.add_key_binding("F6","quality",function()
    mode=mode=="quality" and "auto" or "quality"
    update()
    status()
end)
mp.add_key_binding("F7","confirm-sdr",function()
    if source=="untagged" then confirmed=not confirmed end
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
