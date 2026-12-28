"""Check the Git index and the files that a normal git add would include."""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_SIZE = 1024 * 1024
PRIVATE = re.compile(
    rb"(?i)(?:/(?:home|mnt|Users|Volumes|run/media|root)/|[A-Z]:[\\/]Users[\\/]|"
    rb"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|hf_)[a-z0-9_]{20,})"
)
CONTACT = re.compile(
    rb"(?i)https?://[^\s/]+:[^\s/]+@|[a-z0-9._%+-]{1,64}@[a-z0-9.-]+\.[a-z]{2,}\b"
)
OBSOLETE = re.compile(rb"(?i)(?:anime" + rb"restore|cel" + rb"refine)")
LOCAL = {"data", "runs", ".local", ".venv", "weights", "checkpoints", "dist", "build"}
# Only reviewed README images and lossless comparison crops are allowed. Anime imagery is excluded from MIT.
DEMO_SHA256 = {
    "assets/flare-4k-bilinear.png": "70586247d1da7c2217ff95021d4e65d8ff51cdeee160041a287e0ee5b60dd919",
    "assets/flare-4k-quality.png": "5e900d653789d4ff9f735ffa9e1402ae459b9b1d262f5dcdfc69fddcd4b04e77",
    "assets/fringe-4k-bilinear.png": "92a50d16b2f7d4a5e733c9fbc57c5765af582da10b87fc978a9b9156fd5405af",
    "assets/fringe-4k-quality.png": "1cc9a9419a195a91bb05a485063c51b589611f1370a879bb4fac1e87692759cd",
    "assets/witch-4k-bilinear.png": "1fc02baef5377b4ebdebc99d6eec60c2b2d6ce58a020d972a799440df5afb160",
    "assets/witch-4k-quality.png": "ec14a40598fdaac10b11350479329950c79bbd937c79f4cf4fcf2a160f8e3f5d",
    "assets/bangs.png": "e4a2d2fa9c5deebf9afb0f283fc0ee5d6f78b4d86a0c3468f36a90d16d9c08b3",
    "assets/ashen.png": "3c970c7945aca60f118c2cc93f19508d5e8c0222d5dc42d99944d1e5189c02c0",
    "assets/compare/0-ani4k.webp": "3e0ed5cf7c48d4eab8413ed8e38c2da2d4225ae381ac37f0258e062430436324",
    "assets/compare/0-anime4k_ul.webp": "2f61b4381caeafb24ea90d14fbc9e5a23a909d2787068d022d75ca905b247077",
    "assets/compare/0-anisd.webp": "3b6629fd9d8eeea1f286ed315a63ee033dbeb07f1d7e259fb04495a8cbb854cb",
    "assets/compare/0-artcnn.webp": "15c28c157a9fa51eaf94dd2c46ae6218b408fa980f16602495f445d25e489105",
    "assets/compare/0-bilinear.webp": "73f574d13ff61a9d34dc96b3458108e47e24bea05d75e135ce2dc0861a0af93c",
    "assets/compare/0-ewa_lanczossharp.webp": "f62eea457f3f7f0155e7125e7d10d79e4cdec620cb5ae08d0cd9c75c6895260c",
    "assets/compare/0-fast.webp": "ed136734a91a77439c13e459f7295464a8af440c7e4b5bb65cee33efc51971bb",
    "assets/compare/0-locator.webp": "e0686f6c8e3c2b98a4ff7e16e99010988b518af7246dc0fa42f816fb26269c00",
    "assets/compare/0-nnedi3.webp": "7502acd5d29ca7ebc17d815861639e5b4d02ee5f84818af305750b35f7a543db",
    "assets/compare/0-quality.webp": "edbb213bf4f490b91d137787cda0631117f744b82547fa6d8ef8b936984471b8",
    "assets/compare/1-ani4k.webp": "3939c83b0910ddf8b857dc6d41e5a9df25eeb5a148e762b367d13da863bde18e",
    "assets/compare/1-anime4k_ul.webp": "3406a9e1201221b1c77bbc5dd1cbedc7a6a98430d4d56436898a07cea6af85cb",
    "assets/compare/1-anisd.webp": "80c6d556ccaf17c21d11200700f745266b5e6bc446a9d444e930a70b64544d70",
    "assets/compare/1-artcnn.webp": "d71c5c9558fae7547b1d80063ade16590248e23fb9677b28e6794bfe821452d7",
    "assets/compare/1-bilinear.webp": "c9e286b63d2934b30690e21ebce1c87eed6fedfe00f20220661ff6a5c470a680",
    "assets/compare/1-ewa_lanczossharp.webp": "56df5b048b334d3bebee7431b1e57886eb6641045296c2d421af305db0ef42b3",
    "assets/compare/1-fast.webp": "58defb010ba8ceb30bc5b44ab355acc36b8653e7e658f8323af1e80ad04cc3ef",
    "assets/compare/1-locator.webp": "65c10de2dcc3f746e213cc3d0e5b23df66ce939eac3841f7964d73c64e580ad7",
    "assets/compare/1-nnedi3.webp": "897b24f06e7d342848c7f36c51fdb29ec4148d94458b6cd57cdb9ddb54286104",
    "assets/compare/1-quality.webp": "ad7f28d3fc791c6025c5897f3e830606a564f3fdc34a441a5a835e8c7e145778",
    "assets/compare/2-ani4k.webp": "6cb69a4c01740675d808810febc9610cb1bcf7989c0e49415ca23390296627a6",
    "assets/compare/2-anime4k_ul.webp": "d7aef8621cfd2de2276e16b238dd4437ef7dae61efb44a26e299290806110812",
    "assets/compare/2-anisd.webp": "93ff6f117a8c60c69b551251206d459ad7a34ab7af6a942963c44889bb865892",
    "assets/compare/2-artcnn.webp": "b8e0d4665fbcc32e650f815258b534f4333e328e8ac69c79a1f3b6538efb70c1",
    "assets/compare/2-bilinear.webp": "9e5ee60ea5ba50be73926b0d78302492a2f110464e8bcf2e0d4a579a0690f3e5",
    "assets/compare/2-ewa_lanczossharp.webp": "51a2ac550c1a1e4919278c37ebfd18ad58d043af8738512f5f1554f1f254e256",
    "assets/compare/2-fast.webp": "07d333c6f52806dfefa160fcb8a42307d6bd2e9b814b17c13e347b985c885cd9",
    "assets/compare/2-locator.webp": "f64edd082362984c85b11558e6c81320fa865fa819a2851b7cb55e002c31d1e2",
    "assets/compare/2-nnedi3.webp": "9dd29b6a426bd656eb26111ed02fd1c0938fa7f9e0a264f002cab9d4542feedf",
    "assets/compare/2-quality.webp": "d43a527f5776a6344b651cbe9d54b6ec3fa55e993bdbd26522b72e5dc608c5c1",
    "assets/compare/3-ani4k.webp": "b3a58166f3dd37cad84b971475b28e85726cf82949db5c9c4aa9e2e678d40e1b",
    "assets/compare/3-anime4k_ul.webp": "d5c20109e5be76b4af3e549147500422337f5e17d570fbd1358a37865476bc4d",
    "assets/compare/3-anisd.webp": "5cee6f1086370220d33ac1178a4aa6383208a225e9df4c484b7bf73ad0c8e460",
    "assets/compare/3-artcnn.webp": "18986263a2ba5763748d424ebd5b93a89b30c66ea8f027f68673ab336fc2be34",
    "assets/compare/3-bilinear.webp": "1280f1c17679c88b2a800a9c0df483dd3cd003c4a947ddd5d9d991edf60df39d",
    "assets/compare/3-ewa_lanczossharp.webp": "c46a9a5a44ca446995b7c3b68760df3f4ebe8558ea7fcc0fec0feb01c9d52d65",
    "assets/compare/3-fast.webp": "c91ed6859bfa39e8ac1dd51e6a10b857f6ad163a05f76e905c1d1048aa2fce55",
    "assets/compare/3-locator.webp": "8cb64a56327e2ac271673486603d4befe3bb2ebedefd5af5dc882865c8f75fab",
    "assets/compare/3-nnedi3.webp": "abb8f7983db40ceeb6395b1a1cdfab88171b7634e62bb5b18966df5745283451",
    "assets/compare/3-quality.webp": "714c48d5ea6775769b4f754065ab772b770336f227140fae0def925333a595ae",
    "assets/compare/4-ani4k.webp": "3d356d3d98920b1f1d206c067ef1ed8579dd5fd58003802ddb022186998e4c75",
    "assets/compare/4-anime4k_ul.webp": "a406e5df8fb5c6a18e48adef6eeb64726d180e73fad3206d506d36e47435cd54",
    "assets/compare/4-anisd.webp": "43a05f26e5e2e6683fdfe2c4492a235c7950e146704bf272a3e5a0dda8f7abe3",
    "assets/compare/4-artcnn.webp": "677e29a15dca19af2834b2b25f37d7b427bb7d10a24fd27695328169b64e38c0",
    "assets/compare/4-bilinear.webp": "782c03bcc26a74323bee8de43cb6781bbc880a42a11140789dd0b6ad7ce3e51a",
    "assets/compare/4-ewa_lanczossharp.webp": "33fd7e9c600f9bcadd3ed6e001761f420f6ab21d37047683dae44ee3a7af129c",
    "assets/compare/4-fast.webp": "ea4174ce230b8f201ea1007d3f7fd94f0f09fe098e9e468809aa219aad725378",
    "assets/compare/4-locator.webp": "620f496f7794e0f519dd577d74fa86f071bc725cf2f523be87d7d06b27a60678",
    "assets/compare/4-nnedi3.webp": "c2289553b82775e9892633ed211aa0dd3dced28439f2dcffbcb2090de55d05de",
    "assets/compare/4-quality.webp": "befec6070f4b6ba350e127752d6017c884a64751f8092001d03439d69b1808fa",
    "assets/compare/5-ani4k.webp": "ab5b76fc6df77d4124f0c81184d9a1dbb2714d8c4b4e62bf00460ee4be5d4cbd",
    "assets/compare/5-anime4k_ul.webp": "a5ba64887b544f834452931866826134957a6484bdbf662eb1d283174fd0c622",
    "assets/compare/5-anisd.webp": "83204ddd38f5684f48fecb66cc98a9e2fd48214fb43c96bdf5acd086d1a54693",
    "assets/compare/5-artcnn.webp": "b501805641c62e1f6ef55fd92004951fdd6f7ba2dfa9f2f7b437df70f0cac19e",
    "assets/compare/5-bilinear.webp": "d180dedbbe234928cf1ab7ff8b27e627385bddd2f39d8a9f1807c654fc8818e0",
    "assets/compare/5-ewa_lanczossharp.webp": "50724f15979c27cc095584973e743c17c368b9026a230bbbe3c44147182dd757",
    "assets/compare/5-fast.webp": "4bd57b6fd12a6722079dc39b95cff1cedd5db4586c1b7cd76e7351dcae23282c",
    "assets/compare/5-locator.webp": "acd68b248b329579a2daa3cb3ef5cad007158deda77930d026d41ea864f37d14",
    "assets/compare/5-nnedi3.webp": "e57ff534d1d91fa036e370c961fd556b555972013658708714da7e4e394eac40",
    "assets/compare/5-quality.webp": "e14d31010725953ab71f522e998ff53e881e11a30c0e58f948451855830e7051",
    "assets/compare/6-ani4k.webp": "dc4c940b1d472882ef999db7b85e0c55c5abad6965311fc1f73996a4b0645428",
    "assets/compare/6-anime4k_ul.webp": "dd1af6b21b5fbe90171b26dd43985969f6e43a4903454aea0c3ddf4076cc5848",
    "assets/compare/6-anisd.webp": "2e89ecfed338890cd3e8f13a4fd94693cf8b1e5a204a8d86ae257c38350403ae",
    "assets/compare/6-artcnn.webp": "58b8ee1f14c0a0e70a0093965d1f28ff604eefbe98431f278d2ff31cdc3bda80",
    "assets/compare/6-bilinear.webp": "53b940edfd6439739532e409ccd9bc5a78d6a0073092de0f87cd16eea4df3fa5",
    "assets/compare/6-ewa_lanczossharp.webp": "773833689246f92b0ddb805b8d44ad1cd2f3aa58e60c3930fe57368c913a7165",
    "assets/compare/6-fast.webp": "85fa84de7589ef8b876e2c55dfaa1406eeece78d71e4569c4d0e7b4aeec2cc0f",
    "assets/compare/6-locator.webp": "c32a1cc68d07807931b28bdad1efb69f35fbc7c57a54b0ea581d20d891d0891a",
    "assets/compare/6-nnedi3.webp": "bf3bd0f230fc4f3a974e8801c4fedc13c134c3de0eca30b829db10dc175b7e61",
    "assets/compare/6-quality.webp": "3fd7a889bec77590075dbc6b63c497a05094b85d551111a0c79aa139314fff19",
    "assets/compare/7-ani4k.webp": "94f2ece3b9e8b075a4936d5473457c92e16c24942f8c5a2219bcb8b62015278d",
    "assets/compare/7-anime4k_ul.webp": "8241b7a1dc69f0be84a261e716c6a4d99b99b1a2c8414b7c74b6f84000471a20",
    "assets/compare/7-anisd.webp": "f5b3241b1ea5ba0af4a220c6d136d4d65c28b539e58b43af2f14a603c7c289f4",
    "assets/compare/7-artcnn.webp": "2d0c760f9e93d86ac770b347bd1ceea49f5438bf200d1c5f51c5bbb5ed5080d9",
    "assets/compare/7-bilinear.webp": "bf9134079ac7fb0961a01f7f84661bba31f76c3a0d4b4f45c792a1c48d671e5c",
    "assets/compare/7-ewa_lanczossharp.webp": "cf5f9255034e06afb6a8ef0edf0ca520408c37491d38c210f494fe59e1a3a0be",
    "assets/compare/7-fast.webp": "8a5dca5611691ce1892501134d748f7e2815360bcb8490ff8019a90a85467b7d",
    "assets/compare/7-locator.webp": "a40d584b733dc3f64b23309a4228ad976a0c87ca07669d8aed4be602e04606a9",
    "assets/compare/7-nnedi3.webp": "56515d1e486cc11e4410e78fef67629708c3ba68d49d686dd62f1adbce3c9745",
    "assets/compare/7-quality.webp": "e4add9a484dcfd6e72bd404862584a825389e62a348a2faee61ae44d38a18942",
    "assets/compare/8-ani4k.webp": "796be439e806bb568c08b371d44f4b0dca10467b84f5a0547a4b63af583e9de1",
    "assets/compare/8-anime4k_ul.webp": "ddf3bcce90efab972f57e5002541d0f1099ca6755dedec4ff5e3e8c98ff3ae49",
    "assets/compare/8-anisd.webp": "e5e2f5c940392c6485aacbd82ea0319b3b3ba05e1b8af0c7905db3d60018f130",
    "assets/compare/8-artcnn.webp": "1d0607b0ac78da8245f786c62ba2812c2b244d65f633948b73f20ccd8f95a007",
    "assets/compare/8-bilinear.webp": "046f4790b37e6d6ac34ced9bcc0063ba3dbbe1c679ea23e9aefe0004ec110d5a",
    "assets/compare/8-ewa_lanczossharp.webp": "48aad8d66e1c0627fd7384a2fdb388724862f3155bcb7f8a3e14e0a3d2b5e688",
    "assets/compare/8-fast.webp": "7cfb8e45a8bbac3befdef6136d61a2199b08451c7f0235201982a1e9f21a9eb8",
    "assets/compare/8-locator.webp": "287385fecd8a15f2f3d64c9e05d4cedaaa475085a326c9bf96010f89b916005e",
    "assets/compare/8-nnedi3.webp": "3e4535678c8660fd1592e53c35eff7fed0342ad8a60f3cea1da632b01eef3896",
    "assets/compare/8-quality.webp": "4a8b5b6c6358b95e3900a304a6f8309c15361778561cbe20a59981afeb22a382",
    "assets/lpips.png": "d9ee79a7b9dabfc01f0e4482a2f55007e627f8732f1e9bd68ca0c5b06935e1a0",
    "assets/lpips.zh-TW.png": "ed0320bda2ea4999091379ae01065c6da68a62a9b7911200154552afbd8e7175",
    "assets/psnr.png": "4c6bd62e4b5d9c9cf51a18c6a39a90653d1b689ac8de2391563038b9e1b8d00a",
    "assets/psnr.zh-TW.png": "ab4bcd33d48a1d02336b33f8c8f5c6a7d4b7961463ba97f617a6d621b74c8878",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def check(name, oid=None):
    path = ROOT / name
    if name.split("/", 1)[0] in LOCAL:
        return "local-only directory"
    if oid is None:
        if path.is_symlink() or not path.is_file():
            return "not a regular file"
        size = path.stat().st_size
    else:
        size = int(git("cat-file", "-s", oid))
    # Two lossless 4K detail crops exceed 1 MiB. Require the exact pinned bytes below.
    if size > MAX_SIZE and (name not in DEMO_SHA256 or size > 1_060_000):
        return "over 1 MiB"
    data = path.read_bytes() if oid is None else git("cat-file", "blob", oid)
    if name in DEMO_SHA256:
        if hashlib.sha256(data).hexdigest() != DEMO_SHA256[name]:
            return "unreviewed demo image"
        return None
    if b"\0" in data:
        return "binary content"
    if OBSOLETE.search(os.fsencode(name)) or OBSOLETE.search(data):
        return "obsolete project name"
    for value in (os.fsencode(name), data):
        if PRIVATE.search(value) or (b"@" in value and CONTACT.search(value)):
            return "possible private path or credential"
    return None


def main():
    issues = []
    names = set()
    # Inspect staged bytes even if the working copy was subsequently cleaned.
    for record in git("ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        info, raw = record.split(b"\t", 1)
        mode, oid, stage = info.decode().split()
        name = os.fsdecode(raw)
        names.add(name)
        if mode not in {"100644", "100755"} or stage != "0":
            issues.append((name, "unsupported index entry"))
        elif reason := check(name, oid):
            issues.append((name, "index: " + reason))
    for raw in git("ls-files", "--cached", "--others", "--exclude-standard", "-z").split(b"\0"):
        if raw:
            name = os.fsdecode(raw)
            names.add(name)
            if os.path.lexists(ROOT / name) and (reason := check(name)):
                issues.append((name, "worktree: " + reason))
    for raw in git("ls-files", "--cached", "--ignored", "--exclude-standard", "-z").split(b"\0"):
        if raw:
            issues.append((os.fsdecode(raw), "ignored file in index"))
    for name, reason in issues:
        print(f"{name!r}: {reason}", file=sys.stderr)
    print(f"Checked {len(names)} paths, found {len(issues)} issues.")
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
