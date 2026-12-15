-- Gather fresh Vulkan pass timing histories without overlaying an OSD.
local utils = require 'mp.utils'
local snapshot = os.getenv("ANIMENDER_SNAPSHOT")
local log = assert(io.open(os.getenv("ANIMENDER_TIMINGS"),"w"))
local fired = false
local function record()
    local passes = mp.get_property_native("vo-passes")
    if passes and passes.fresh and #passes.fresh > 0 then
        local item = {
            passes=passes.fresh, position=mp.get_property_number("time-pos"),
            dimensions=mp.get_property_native("osd-dimensions"),
            dropped=mp.get_property_number("frame-drop-count"),
            decoder_dropped=mp.get_property_number("decoder-frame-drop-count"),
            fps=mp.get_property_number("container-fps"),
            context=mp.get_property("current-gpu-context")
        }
        log:write(utils.format_json(item).."\n")
        log:flush()
    end
end
mp.register_event("playback-restart",function()
    if fired then return end
    fired=true
    if snapshot then
        mp.add_timeout(0.4,function()
            record()
            mp.commandv("screenshot-to-file", snapshot,"video")
            mp.commandv("quit")
        end)
    else
        mp.add_periodic_timer(0.25,record)
    end
end)
