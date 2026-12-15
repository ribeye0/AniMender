-- Capture one paused 4K frame for either the conventional or neural path.
mp.register_event("file-loaded", function()
    mp.add_timeout(1.2, function()
        local d = mp.get_property_native("osd-dimensions")
        local passes = mp.get_property_native("vo-passes").fresh
        local mode = os.getenv("AM_CAPTURE_MODE")
        local count = 0
        for _, pass in ipairs(passes) do
            if pass.desc:find("AniMender", 1, true) then
                if pass.desc ~= "AniMender x2 layer " .. count then
                    mp.msg.error("Unexpected model pass")
                    mp.commandv("quit", "1")
                    return
                end
                count = count + 1
            end
        end
        local shaders = #mp.get_property_native("glsl-shaders")
        local expected = (mode == "quality" and count == 8 and shaders == 1)
            or (mode == "bilinear" and count == 0 and shaders == 0)
        if not expected or not mp.get_property_native("pause")
            or mp.get_property("scale") ~= "bilinear"
            or mp.get_property("cscale") ~= "ewa_lanczos"
            or d.w ~= 3840 or d.h ~= 2160 or d.ml+d.mr+d.mt+d.mb ~= 0 then
            mp.msg.error("Unexpected scale, size or shader count")
            mp.commandv("quit", "1")
            return
        end
        mp.commandv("screenshot-to-file", os.getenv("AM_SCREENSHOT"), "window")
        mp.commandv("quit")
    end)
end)
