"""Portable checks for the limited timing window and opt-in mpv controller."""

import hashlib
import re
import shutil
import subprocess
import unittest
from pathlib import Path

from animender.experiments.p13_speed import FPS, SHADERS, measure
from animender.sr_channels import RESTORE_WHEN, SR_WHEN


class SpeedTest(unittest.TestCase):
    def rows(self, ms=20, drops=0):
        labels = re.findall(
            r"^//!DESC (.*)$", SHADERS["edge"].read_text(), re.MULTILINE
        )
        labels = list(dict.fromkeys(v for v in labels if v != "AniMender clear history"))
        self.assertEqual(len(labels), 14)
        return [
            {
                "kind": "begin" if j == 0 else "end" if j == 30 else "poll",
                "seconds": 5 + j / 2,
                "position": 905 + j / 2,
                "context": "waylandvk",
                "fps": FPS,
                "speed": 1,
                "dimensions": {
                    "w": 3840,
                    "h": 2160,
                    "ml": 0,
                    "mr": 0,
                    "mt": 0,
                    "mb": 0,
                },
                "dropped": 1 + (drops if j == 30 else 0),
                "decoder_dropped": 0,
                "passes": [
                    {
                        "desc": n,
                        "samples": [
                            int(ms * 1e6 / len(labels)) + t for t in range(12 * j, 12 * j + 24)
                        ],
                    }
                    for n in labels
                ],
            }
            for j in range(31)
        ]

    def test_time_gates(self):
        result, samples = measure(self.rows(), SHADERS["edge"])
        self.assertTrue(result["passed"])
        self.assertEqual(len(samples), 360)
        self.assertFalse(measure(self.rows(drops=1), SHADERS["edge"])[0]["passed"])
        self.assertFalse(measure(self.rows(ms=34), SHADERS["edge"])[0]["passed"])

    def test_paths(self):
        rows = self.rows()
        rows[2]["dimensions"]["ml"] = 1
        with self.assertRaises(ValueError):
            measure(rows, SHADERS["edge"])
        with self.assertRaises(ValueError):
            measure(self.rows()[:-1], SHADERS["edge"])
        with self.assertRaises(ValueError):
            measure(self.rows(), SHADERS["fast"])

    def test_bilinear_profile(self):
        rows = self.rows()
        for row in rows:
            row.update(scale="bilinear", cscale="ewa_lanczos", shaders=0)
            row["passes"] = [dict(row["passes"][0], desc="color decoding")]
        self.assertTrue(measure(rows, None)[0]["passed"])
        for field, value in (("scale", "lanczos"), ("shaders", 1), ("cscale", "bilinear")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                measure([dict(row, **{field: value}) for row in rows], None)

    def test_package(self):
        script = Path("examples/mpv/animender.lua").read_text()
        for path in SHADERS.values():
            self.assertIn(hashlib.sha256(path.read_bytes()).hexdigest(), script)
        for name in ("Fast", "Quality"):
            code = Path(f"GLSL/AniMender-{name}-x2.glsl").read_text()
            gates = re.findall(r"^//!WHEN (.*)$", code, re.M)
            if name == "Fast":
                self.assertEqual(gates, [SR_WHEN] * 8)
            else:
                small = SR_WHEN + " HOOKED.w 1920 > ! * HOOKED.h 1080 > ! *"
                large = SR_WHEN + " HOOKED.w 1920 > ! HOOKED.h 1080 > ! * ! *"
                self.assertEqual(gates, [SR_WHEN] + [small]*11 + [large]*11 +
                                 [SR_WHEN + " !", SR_WHEN, SR_WHEN])

        restore = Path("GLSL/AniMender-Restore-x1.glsl").read_text()
        self.assertEqual(re.findall(r"^//!WHEN (.*)$", restore, re.M), [RESTORE_WHEN] * 8)

    def test_upscale_gate(self):
        # Evaluate the exported mpv condition, including the exact 1.3x boundary.
        def enabled(w, h, src_w=1920, src_h=1080, gate=SR_WHEN):
            values = {"HOOKED.w": src_w, "HOOKED.h": src_h, "OUTPUT.w": w, "OUTPUT.h": h}
            stack = []
            for token in gate.split():
                if token == "!":
                    stack.append(not stack.pop())
                elif token in ("=", "<", "*", "+"):
                    b, a = stack.pop(), stack.pop()
                    stack.append({"=": a == b, "<": a < b, "*": a * b, "+": a + b}[token])
                else:
                    stack.append(values[token] if token in values else float(token))
            self.assertEqual(len(stack), 1)
            return bool(stack[0])

        for w, h in [(2496, 1404), (2560, 1440), (3840, 2160), (5120, 2880)]:
            self.assertTrue(enabled(w, h))
        for w, h in [(1920, 1080), (2495, 1404), (2496, 1403), (3440, 1390), (2400, 2160)]:
            self.assertFalse(enabled(w, h))
        for w, h in [(480, 360), (641, 361), (854, 480), (720, 480), (960, 540),
                     (1280, 720), (1280, 540), (1920, 1079), (1919, 1080), (1920, 1080),
                     (720, 1280), (2560, 1440), (3840, 2160)]:
            x, y = (w * 13 + 9) // 10, (h * 13 + 9) // 10
            self.assertTrue(enabled(w, h, w, h, RESTORE_WHEN))
            self.assertTrue(enabled(x, y, w, h))
            self.assertFalse(enabled(x - 1, y, w, h))
            self.assertFalse(enabled(x, y - 1, w, h))
        for w, h in [(320, 240), (640, 359), (1920, 300)]:
            self.assertFalse(enabled(w, h, w, h, RESTORE_WHEN))
            self.assertFalse(enabled(3840, 2160, w, h))

    @unittest.skipUnless(shutil.which("lua"), "Lua not installed")
    def test_controller(self):
        subprocess.run(
            ["lua", "-"],
            text=True,
            check=True,
            input="""
local events,keys,props={},{},{}
local meta={width=1920,height=1080,pix_fmt="yuv420p"}
local decoded={}
local v={w=1920,h=1080}
local dim={w=3840,h=2160,ml=0,mr=0,mt=0,mb=0}
local live
local opts={other="keep"}
local ids={["Restore-x1"]="fast",["Fast-x1"]="old",["Fast-x2"]="fast2",["Quality-x2"]="sr"}
local hashes={}
for key,id in pairs(ids) do
 if id~="old" then
 local f=assert(io.popen("sha256sum GLSL/AniMender-"..key..".glsl"))
 hashes[id]=f:read("*l")
 f:close()
 end
end
package.preload["mp.utils"]=function() return {file_info=function()return {} end,parse_json=function() return {streams={meta}} end} end
mp={
 find_config_file=function(path) return ids[path:match("AniMender%-(.-)%.glsl")] end,
 add_key_binding=function(k,_,cb) keys[k]=cb end,
 register_event=function(e,cb) events[e]=cb end,
 observe_property=function(k,_,cb) props[k]=cb end,
 get_property=function() return "local.mkv" end,
 get_property_number=function() return 1 end,
 get_property_native=function(k) if k=="glsl-shader-opts" then return opts elseif k=="osd-dimensions" then return dim elseif k=="video-out-params" then return v elseif k=="video-params" then return decoded elseif k=="glsl-shaders" then return {live} end end,
 set_property_native=function(k,val) if k=="glsl-shader-opts" then opts=val;return true end;assert(k=="glsl-shaders" and #val<=1);live=val[1];return true end,
 msg={verbose=function()end,info=function()end},osd_message=function()end,add_timeout=function()end,
 command_native=function(c) return {status=0,stdout=hashes[c.args[3]] or "mock"} end
}
local current=hashes.sr
local message
mp.msg.info=function(msg) message=msg end
mp.msg.warn=function(msg) message=msg end
local function check(quality, expected)
 hashes.sr=quality
 message=nil
 dofile("examples/mpv/animender.lua")
 assert(message and message:find(expected,1,true), message)
end
check(nil,"Missing or unverified")
check(string.rep("0",64),"Missing or unverified")
check("305edf283e46708ff0b7c677f945f6eac96330b16c1d31d8164f5df2edc85494","Mixed")
assert(next(keys)==nil and next(props)==nil)
local current2=hashes.fast2
hashes.old="b5ab9de76ffe9e841efeee86b97b20278d78a181a49e9b6553cdec87cffa257c"
hashes.fast2="5af7cbea591da2efd4d59ba7830ed2ce19e2edb5a86ee92e3352346e65c88875"
check("17399a36f53ba23be813309b3810fa4402731a58f79c5b8cbc8860a4221dec06","shader set v1.1.0")
check("69a4701ddb1f5e959566fe144fb2a6aeb47ebfb7f8d7190c1a8f1a49d41bed34","shader set v1.0.1")
hashes.fast2=current2
events,keys,props={},{},{}
check(current,"shader set v1.2.0")
local function load() events["start-file"]();events["file-loaded"]() end
load();assert(live=="fast2")
assert(keys.F7==nil)
keys.F6();assert(live=="sr")
local epoch=assert(tonumber(opts.k128_epoch))
events["seek"]();assert(opts.k128_epoch=="0")
events["playback-restart"]();assert(tonumber(opts.k128_epoch)>epoch)
keys.F6();assert(live=="fast2" and not opts.k128_epoch and opts.other=="keep")
keys.F8();assert(live=="fast")
keys.F8();assert(live=="fast2")
keys.F9();assert(not live)
keys.F9();assert(live=="fast2")
dim.w=1920;props["osd-dimensions"]();assert(live=="fast")
dim.w=3840;props["osd-dimensions"]();assert(live=="fast2")
keys.F6();assert(live=="sr")
local function resize(w,h,ml,mr,mt,mb)
 dim={w=w,h=h,ml=ml or 0,mr=mr or 0,mt=mt or 0,mb=mb or 0}
 props["osd-dimensions"]()
end
-- Account for pillarboxing and letterboxing independently on a 4K surface.
resize(3840,2160,672,672,378,378);assert(live=="sr")
resize(3840,2160,673,672,378,378);assert(live=="fast")
resize(3840,2160,672,672,378,379);assert(live=="fast")
resize(2560,1440);assert(live=="sr")
resize(2495,1404);assert(live=="fast")
resize(2496,1404);assert(live=="sr")
keys.F6();assert(live=="fast2")
resize(2496,1403);assert(live=="fast")
resize(5120,2880);assert(live=="fast2")
keys.F8();resize(2560,1440);assert(live=="fast")
keys.F8();assert(live=="fast2")
keys.F9();resize(2496,1404);assert(not live)
keys.F9();assert(live=="fast2")
load();assert(live=="fast2")
meta.color_transfer="smpte2084";load();keys.F6();assert(not live)
meta.color_transfer="bt709";meta.color_space="bt709";meta.color_primaries="bt709"
load();assert(live=="fast2")
live="external";keys.F6();assert(live=="external")
events["end-file"]();assert(live=="external")
live=nil;load();assert(live=="fast2")
v.gamma="hlg";props["video-out-params"]();assert(not live)
v.gamma="bt.1886"
local function tags(matrix, transfer, primaries)
 meta.color_space,meta.color_transfer,meta.color_primaries=matrix,transfer,primaries
 load()
end
local function blocked()
 assert(not live)
 for _,key in ipairs({"F6","F8","F9","F9"}) do keys[key]();assert(not live) end
end
-- SDR transfers remain valid with SD matrices and wide-gamut primaries.
tags("smpte170m","smpte170m","smpte170m");assert(live=="fast2")
tags("bt470bg","bt709","bt470bg");assert(live=="fast2")
tags("bt709","iec61966-2-1","bt709");assert(live=="fast2")
v.primaries="bt.2020";meta.pix_fmt="yuv420p10le"
tags("bt2020nc","bt2020-10","bt2020");assert(live=="fast2")
keys.F6();assert(live=="sr")
resize(1920,1080);assert(live=="fast")
resize(3840,2160);assert(live=="sr")
tags("bt2020nc","bt709","bt2020");assert(live=="fast2")
for _,size in ipairs({{480,360},{641,361},{854,480},{960,540},{1024,768},
                       {1280,720},{720,1280},{1920,800},{1920,1080},{2560,1440},{3840,2160}}) do
 local w,h=size[1],size[2]
 meta.width,meta.height,v.w,v.h=w,h,w,h
 local x,y=math.ceil(w*13/10),math.ceil(h*13/10)
 resize(x,y);load();assert(live=="fast2")
 keys.F6();assert(live=="sr")
 resize(x,y,1,0,0,0);assert(live=="fast")
 resize(x,y,0,0,1,0);assert(live=="fast")
 resize(x,y);assert(live=="sr")
 tags("bt2020nc","smpte2084","bt2020");blocked()
 tags("bt709","bt709","bt709");assert(live=="fast2")
end
meta.width,meta.height,v.w,v.h=640,359,640,359
resize(3840,2160);load();assert(not live)
v.w,v.h=854,480;props["video-out-params"]();assert(live=="fast2")
v.h=359;props["video-out-params"]();assert(not live)
v.w,v.h=3840,2160;props["video-out-params"]();assert(live=="fast")
meta.width,meta.height,v.w,v.h=1920,1080,1920,1080
-- Unspecified fields default to SDR without bypassing any explicit signal.
tags(nil,nil,nil);assert(live=="fast2")
tags("bt2020nc",nil,"bt2020");assert(live=="fast2")
tags("unknown","unspecified","");assert(live=="fast2")
tags("bt709",nil,nil);assert(live=="fast2")
tags(nil,"arib-std-b67",nil);blocked()
tags(nil,"log100",nil);blocked()
tags("bt2020nc","smpte2084","bt2020");blocked()
tags("bt2020nc","arib-std-b67","bt2020");blocked()
tags(nil,"smpte2084",nil);blocked()
tags("bt709","log100","bt709");blocked()
tags("unsupported","bt709",nil);blocked()
tags("bt709","bt709","unsupported");blocked()
for _,name in ipairs({"DOVI configuration record","Dolby Vision metadata","HDR10+",
                      "Mastering display metadata","Content light level metadata"}) do
 meta.side_data_list={{side_data_type=name}}
 tags("bt2020nc","bt2020-10","bt2020");blocked()
 tags(nil,nil,nil);blocked()
end
meta.side_data_list=nil
-- Runtime HDR indicators must win even when ffprobe reports SDR.
tags("bt2020nc","bt2020-10","bt2020");assert(live=="fast2")
decoded.gamma="pq";props["video-params"]();blocked()
decoded.gamma="bt.1886";load();assert(live=="fast2")
v.gamma="hlg";props["video-out-params"]();blocked()
v.gamma="bt.1886"
for field,value in pairs({["sig-peak"]=4.9,["max-cll"]=1000,["max-fall"]=400}) do
 decoded[field]=value
 load();blocked()
 decoded[field]=nil
end
decoded.gamma="pq"
tags(nil,nil,nil);blocked()
decoded.gamma="bt.1886";load();assert(live=="fast2")
v.gamma="hlg";props["video-out-params"]();assert(not live)
v.gamma="bt.1886";props["video-out-params"]();assert(live=="fast2")

""",
        )
