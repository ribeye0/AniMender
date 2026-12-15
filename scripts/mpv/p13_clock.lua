-- Sample overlapping GPU timer histories. Both boundaries use the same wall clock.
local utils = require "mp.utils"
local log = assert(io.open(os.getenv("AM_CLOCK"), "w"))
local start, timer
local function sample(kind)
    local history = mp.get_property_native("vo-passes")
    if not history or not history.fresh or #history.fresh == 0 then return end
    local row = {
        kind=kind, seconds=mp.get_time()-start,
        position=mp.get_property_number("time-pos"),
        fps=mp.get_property_number("container-fps"),
        speed=mp.get_property_number("speed"),
        context=mp.get_property("current-gpu-context"),
        dimensions=mp.get_property_native("osd-dimensions"),
        scale=mp.get_property("scale"),
        cscale=mp.get_property("cscale"),
        shaders=#mp.get_property_native("glsl-shaders"),
        passes=history.fresh,
        dropped=mp.get_property_number("frame-drop-count"),
        decoder_dropped=mp.get_property_number("decoder-frame-drop-count")
    }
    log:write(utils.format_json(row).."\n")
    log:flush()
end
mp.register_event("playback-restart",function()
    if start then return end
    start=mp.get_time()
    timer=mp.add_periodic_timer(0.25,function() sample("poll") end)
    mp.add_timeout(5,function() sample("begin") end)
    mp.add_timeout(20,function()
        timer:kill()
        sample("end")
        log:close()
        mp.commandv("quit")
    end)
end)
