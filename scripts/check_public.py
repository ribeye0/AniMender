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
    "assets/bangs.png": "2dcedc2e5d66f772209c9da276fba1ea12b4ae8e8ee7a3d2b19fbc1cd1a909d3",
    "assets/ashen.png": "be62c25a7ffc274947aee210e1b405115e21c69b3bdfe3b85156c25dd197842b",
    "assets/compare/360p-0-ani4k.webp": "5c6363c30462e130f02d213b60060d96b6bb63799cb09ffeb4ccf53632abba54",
    "assets/compare/360p-0-anime4k_ul.webp": "ad5b638a6ef1a5c2dc93dba3d8a71c519c72c8db2c7152c645aa68f6a00a0640",
    "assets/compare/360p-0-anisd.webp": "9a2cdf7595356040639c549a834cacb0517db81fc48884e6f68c30af0dcd62b5",
    "assets/compare/360p-0-artcnn.webp": "f46cd6d446ca43e8be4f283eb24227fc2983695120a2db771e5a8f57463efddb",
    "assets/compare/360p-0-bilinear.webp": "eeb781395a9a7bf0a2001b284991e3584ceb0dfa1c2e11fe7b7b23931fa24fe3",
    "assets/compare/360p-0-ewa_lanczossharp.webp": "e6534e7b565846e748d1dc0227093524688953f7ce6fcc8251f2c9e78808bde8",
    "assets/compare/360p-0-fast.webp": "495c21d83a720ec00033652f2f6faee70acb860ac6e0e6584a4c708221b490ad",
    "assets/compare/360p-0-locator.webp": "16aa0f757ad68c35e050d1b6251776cb14d9d445195476465ed7a40c6078f56d",
    "assets/compare/360p-0-nnedi3.webp": "1b90e6860836e72f42c139d8afc7043af63a2abc1ea513e188045a950b6e5642",
    "assets/compare/360p-0-quality.webp": "09acbbc5925b627f91aa9bb94fe67936ed71fa4d5f12fc7d13409cad06878f2b",
    "assets/compare/360p-1-ani4k.webp": "4a6d3a04c69a1c0daf46e765c4ca753133da29d9aedd5052cd3e20cb7760f92a",
    "assets/compare/360p-1-anime4k_ul.webp": "1700a53e548b9f66977bed273429dfbca11e9bd9de73cc7eb6f5a4848fb1c99d",
    "assets/compare/360p-1-anisd.webp": "b46dce5286e1208f50737bcc27be7b29d3f898b0cb8877060176aa1a60bdc6ec",
    "assets/compare/360p-1-artcnn.webp": "1889df5cafc52ea8dd7f9b91da9885c76093cafa8c8c7e802d00261b0be9f247",
    "assets/compare/360p-1-bilinear.webp": "97b088ff4190c9bdd97cbcfc6f61e6460099c35a4fc9a43fa9603cad2db5c9b7",
    "assets/compare/360p-1-ewa_lanczossharp.webp": "940c94ff76ba291fd3b98cc2d9daf7ade85f3858b5f1c9a6c6e9d5c46daac608",
    "assets/compare/360p-1-fast.webp": "afe806395dcc50efbafa0b91a4dfd868cab6684cd05d330e93207567516a0dff",
    "assets/compare/360p-1-locator.webp": "2a9983f25c6d5e82d9cad9e5cf87608753cc3e2ecefaf3c5d53c072a50cd1f49",
    "assets/compare/360p-1-nnedi3.webp": "6d1587a3a50ef58605e9d75c5b435c64d73b0ae462163286c8c2fff38d4c6693",
    "assets/compare/360p-1-quality.webp": "8a822e4e7a96d1d89eb3283fc97ab27e08c3d3ebc7e687eb711802458c31d65b",
    "assets/compare/360p-2-ani4k.webp": "0b812674986d32626c24f2f5887324179d85413e0e93057d699e34b659ba14c0",
    "assets/compare/360p-2-anime4k_ul.webp": "b4a747f40ba495b07ca7bcce3e2c98715039b6ad1fde90f07eb98b416a5ce229",
    "assets/compare/360p-2-anisd.webp": "5494f6eb1838a0731d4eb0e657580b8a5a1de0d5bc10c979634b5db5e28e58a9",
    "assets/compare/360p-2-artcnn.webp": "2b8ba6293ef00aade4fc80b3d13882f544edc38ea26f263816a20bf2ae4b40fe",
    "assets/compare/360p-2-bilinear.webp": "c1b6f060f4c16a5388ee0cb00ee3ceada0729ab3483e11073abf8aea856a3c9c",
    "assets/compare/360p-2-ewa_lanczossharp.webp": "43c7482a8071752737158454d2bc7d738c0633c380b7ffd8306cd27b4bf5d59d",
    "assets/compare/360p-2-fast.webp": "5f64e2452b3d072823478127b4a43aa5b4b2cce9d1c317a3c43a3564bc709718",
    "assets/compare/360p-2-locator.webp": "fc5390c75d4bb02a1f33d52a7440908fe9061338a5e134a2c674639fa217f461",
    "assets/compare/360p-2-nnedi3.webp": "61d7dba408a96a3f122624a7b1a391c8fcccc6f2f19c23f2fbd7875d170a3e0b",
    "assets/compare/360p-2-quality.webp": "fb9e71ede46409ba5b31fb081b4bb29ce9ec6f128e1c0af269306d141d45c701",
    "assets/compare/360p-3-ani4k.webp": "98c7d368bb3bb8b3e00fda887597b7ff4b90c392bca9265c13a21bd3d4760db4",
    "assets/compare/360p-3-anime4k_ul.webp": "f535c07436750dd88cb93db881a00cc0d00d8573671625d16c184845d3b180ef",
    "assets/compare/360p-3-anisd.webp": "5eb456bc541ae605abac51a6d643892fcdaad60e60f74c75f1c39182b67a5b91",
    "assets/compare/360p-3-artcnn.webp": "fa41df5846c53c234e283768210f3eb218efbce8ea08e2a3232aafd20ec28529",
    "assets/compare/360p-3-bilinear.webp": "be852f016bf3e53f74241977c0b8f57c59f225632874d77185a353e0586c0e77",
    "assets/compare/360p-3-ewa_lanczossharp.webp": "c828a30c26c8c89df2ed584f86f07fd46702caf174e8646662e53234731fd4d6",
    "assets/compare/360p-3-fast.webp": "c251b7b217f84bc287ea0827be68b3fa9a49190854711ba6f863ec083b6ced7a",
    "assets/compare/360p-3-locator.webp": "a49a70a52b83be43293652a58ee5d3a95e4676e398071301608a6248fde3e13b",
    "assets/compare/360p-3-nnedi3.webp": "2fb1045c868e8396e60f7ad0e77a6096e51134f83b8c3685ab5828b818c544c3",
    "assets/compare/360p-3-quality.webp": "bfbfb4a6dfe13248c74967da7bca6f2fccf0b71c2fa3028183b35fa8308b9c2f",
    "assets/compare/360p-4-ani4k.webp": "2e02d42b0ce5b0c0d0147552817c1f8925e4470a7e70be6773d8e5d54185bd69",
    "assets/compare/360p-4-anime4k_ul.webp": "50c7bb4bd83d8317b559e6060a1a5032873ff6ec52d0125af8bd836d776915f9",
    "assets/compare/360p-4-anisd.webp": "277073de0320160c5658958d93fb17efa9f233fded402d25e81e78afc9823c7b",
    "assets/compare/360p-4-artcnn.webp": "c2454a1d90cb0ed170f8d192ed14391e548b0a9defca5ca8c8575bc9bf36fef0",
    "assets/compare/360p-4-bilinear.webp": "cd1ef614650cd61b8037bc4bc19724381ff19bc713fb1c7839daf8a74cb870b0",
    "assets/compare/360p-4-ewa_lanczossharp.webp": "453de17014ff002836f16a3a7ee7b141cf2e13615f810e89f3993fe9f0618209",
    "assets/compare/360p-4-fast.webp": "bb54d25425b97ebbeef2fba5c4ec98613c1ce54f682a51e9c65d7d86b9500f6b",
    "assets/compare/360p-4-locator.webp": "b65e4e999ce860ba75b5ab0811386c90510e97a85a250a8baa4fe1c3e170e920",
    "assets/compare/360p-4-nnedi3.webp": "7c523df6fd21f07a27b62f11cc9b87724a4a20ed3f11e29c247acaaacf6a8685",
    "assets/compare/360p-4-quality.webp": "a9b54867eb0bfd07b4fc167bf3093cd11ca7e8bfc635732ce2f3863b1f37ad6e",
    "assets/compare/360p-5-ani4k.webp": "397b5a7455bbce1e0a467fc13dce5309990ae57d103102afeb9179a9e0a1a43c",
    "assets/compare/360p-5-anime4k_ul.webp": "284459dd37dd429b7965fa76366e2762f929268acec8b5e0461126ca7ad2b451",
    "assets/compare/360p-5-anisd.webp": "615b78139cdac4b7df9b5a11d0100a4470bbc0d4cf01916614b8824ca05caa5e",
    "assets/compare/360p-5-artcnn.webp": "4094e2f256217e8a256a6a8ec53d8ff6b3b9df9a939a1ec905eadaeb9f3f571a",
    "assets/compare/360p-5-bilinear.webp": "8aa54a666093731839d6de10e09eb9c88293899479be9b22858a31863ec242f1",
    "assets/compare/360p-5-ewa_lanczossharp.webp": "8cef58e087a9d4975516bac08e1b104fd0217391697cdc16092d6d9d78436e7f",
    "assets/compare/360p-5-fast.webp": "bc26305023bdb6ec69a37f508496e5da9129c78e838f8ee762c7889e032d87c6",
    "assets/compare/360p-5-locator.webp": "8091abfbd9543f562788ce73ad7f517d615ccef754da9d89c50b2ee29bc1fcf7",
    "assets/compare/360p-5-nnedi3.webp": "759fe2f5da033d72e886e263195d249521c95701bdeeec9651df356467245bae",
    "assets/compare/360p-5-quality.webp": "41fcb93dfe10bb701494b009be5970e29ce631b7db1a0989fb3e169dfef2f2ab",
    "assets/compare/360p-6-ani4k.webp": "a6c1bdb77401e569f938debccfb97df1d869f31578722061dc242ea0081bb433",
    "assets/compare/360p-6-anime4k_ul.webp": "e08ee39faff1fc40d9aeb40a7f2a026704b4b5b19674fcb2706a30a7958c00bf",
    "assets/compare/360p-6-anisd.webp": "3af9e05ae620be0160ee5cb1e82206fe10b1817c97a50586088e1ae14a4b57d1",
    "assets/compare/360p-6-artcnn.webp": "408f031cbe37d266e42c210d62256bb24962f8a6f75c032e6edf51584ce9c2b7",
    "assets/compare/360p-6-bilinear.webp": "f14bbe6eb792bd7018b654c6b92a7759e22315550bc9941b9ba4db89313176e3",
    "assets/compare/360p-6-ewa_lanczossharp.webp": "f698d170f6df98ff8aa91ee29fe0e48730301ce4e73bc78340420c9127be1802",
    "assets/compare/360p-6-fast.webp": "c067f6f61970b6096b67576e86af3af93b6752785d6e14debe003d0c4782be97",
    "assets/compare/360p-6-locator.webp": "53d10bf1bf07a20713762cb3e1bd760864536e6f5268497ebffce727f9b4b3f9",
    "assets/compare/360p-6-nnedi3.webp": "f23c73f30de1f350264845953d2725826d275b85d65bd51e2f8d221fc33d398d",
    "assets/compare/360p-6-quality.webp": "b3a03b01d75c1e4a2fd1cec7f663de7cd926a1040979c366ae99882226388b65",
    "assets/compare/360p-7-ani4k.webp": "8d63fd150fb9c46fa637a92483f87c098b28bf3965ba8443ef0a5cb094360a3b",
    "assets/compare/360p-7-anime4k_ul.webp": "459a398a88f7a9409763b1ab939f1b669b56f0a8f55715f3363e276c534ef75c",
    "assets/compare/360p-7-anisd.webp": "3ad47e99427b6f73b279f939e2d867597d9ca4eec144ec277da126fc1261e1b5",
    "assets/compare/360p-7-artcnn.webp": "e9739b9d1ade4929fda33c679077be25e26d1afc0cf37999460888d060a19955",
    "assets/compare/360p-7-bilinear.webp": "5f8959287f88612267c70fdc5eb7c8f15323c0be96bb5640cd9c6c8f9a20d5fd",
    "assets/compare/360p-7-ewa_lanczossharp.webp": "5c8240c0a4bcd33e03dfc7fd733ade3bab7e6bb300157095bdcde096cb8106d6",
    "assets/compare/360p-7-fast.webp": "10161dd254260831d5e27985f60ba952a5b5b235101f743096ca3351cae996ac",
    "assets/compare/360p-7-locator.webp": "7033d55b4788cb9684481dcb84804fb991e3675f7133f7325dcbeaa141a7c99a",
    "assets/compare/360p-7-nnedi3.webp": "ef6c690ac624dcc5682d16c661dbaeb0b0676f1f30d3dbd91b63ed2a340631ab",
    "assets/compare/360p-7-quality.webp": "53aae7ed82a1c6db5201b8d4e8bcb14fccdc4b6b41d7f36eebb800175e5d9faa",
    "assets/compare/360p-8-ani4k.webp": "83ffeb00489f41a66ed68e54ad208c19686d2b021ef3a0b16dbbb8352f4be597",
    "assets/compare/360p-8-anime4k_ul.webp": "780998717bf2ffb65bc376b4f27600c87aa043fdfce9fde7eb058f9b8cf458f9",
    "assets/compare/360p-8-anisd.webp": "4198f4cb3bcfaba5851e51628f25423d9f5c1df5ba6f1053002382044fd50fdb",
    "assets/compare/360p-8-artcnn.webp": "e481a822a1368f37ee44673b4617ebe0b67fb8f9a5e5421d484f47bb12a2b500",
    "assets/compare/360p-8-bilinear.webp": "030d403ac459940e7d7392a041d7e1c4c402dfcb2169a274506620c239fb926e",
    "assets/compare/360p-8-ewa_lanczossharp.webp": "9b03d864882d4ab694d8dbbaaadcc835fa4812338ffa2eacdf39416dbbe90cc6",
    "assets/compare/360p-8-fast.webp": "f451913fd5c2f6390562755d04d9648de923597c43f76af616ccf515b7c40078",
    "assets/compare/360p-8-locator.webp": "5acaa9568cb0f1e75ec7688f5e09d020583285a754015e658903452cb5433d85",
    "assets/compare/360p-8-nnedi3.webp": "f0e225b8c5bfe66739388b873b4002c0b3aa74bcf81222d41b85dfc38e70afb7",
    "assets/compare/360p-8-quality.webp": "7a3b85a09cc3f1e80e00b2eb7574b0c19d810ab124f71f3ee043a4ce1d09abdc",
    "assets/compare/540p-0-ani4k.webp": "d581894787a6243b00a73310968a05a54b1d1d28a76951b0ee192e13cdb64af0",
    "assets/compare/540p-0-anime4k_ul.webp": "56fb03a4e5f72f6dc1ec6d27b8031d2c0cf676f96a940507da499126ada87abc",
    "assets/compare/540p-0-anisd.webp": "aa7ef629471c82cfd94bafd24698692d13ef33dc2dc694d19bde09b8ee3af0dd",
    "assets/compare/540p-0-artcnn.webp": "d95c10d5b55629e029da79ddbbfdcbb8a76082f57078a042fb8d64fdd04bfe76",
    "assets/compare/540p-0-bilinear.webp": "937bbc472c88e9696be14df97c892dd8eec50ba65fe301dfc23bd3a2a63cb5c0",
    "assets/compare/540p-0-ewa_lanczossharp.webp": "9aec632e2a29187f93c21e24b043ba40270cf6e2fadf3af6eff8576cce5e3788",
    "assets/compare/540p-0-fast.webp": "d9feeee3f7af76bde09439ba230a3fe81b7de1eea32d0725d43cebdb798e3a5f",
    "assets/compare/540p-0-locator.webp": "ecaee3fb2941ba8a6828aaefb986a33dec6841173105cb9e0b31c08d339d1f84",
    "assets/compare/540p-0-nnedi3.webp": "94e4ab3733906a2c748bc3d1a2bb4c368aaf0bbfd9b92429951a569294cf7230",
    "assets/compare/540p-0-quality.webp": "898df91214ccb241c94d746e232631eac021f7dbe2f7fb6ef3cb8b060fe54f4d",
    "assets/compare/540p-1-ani4k.webp": "741fa7d7653dd5173d8295c8a05ec5b798e090a1587b2d685ed21d70f9088cf5",
    "assets/compare/540p-1-anime4k_ul.webp": "8abac91ccb76bb3d09fc5831a843a6f41c59a2893313fd4a56b970b051bfbf30",
    "assets/compare/540p-1-anisd.webp": "cff147a7e918edf491ec4411525fa505bcfe9954641dd952f13e1f2bcea33c4a",
    "assets/compare/540p-1-artcnn.webp": "52c20443fc1c10eed3c013b2fe7e3996182584d8b2d1400380982b6a08d5d041",
    "assets/compare/540p-1-bilinear.webp": "c4a3f35bdde97023c65d38ca9501267d4e931d58b142106d3d9763d8351a9699",
    "assets/compare/540p-1-ewa_lanczossharp.webp": "d3567fcc391cf099379bc0c6c8197071d1af4165839193037d0ae9f1882c3306",
    "assets/compare/540p-1-fast.webp": "b68613d223ae274056b9b4e48aaa15fed43e5449e6062727fa213e13ce451c19",
    "assets/compare/540p-1-locator.webp": "7eb80b512b100f3cf89510340e12576b44f72858e40898cedb5a37fa2ce91fe2",
    "assets/compare/540p-1-nnedi3.webp": "3e055c6a4fc560f271c6d3a605285670ea6d8f1690cc667af150851a007dd311",
    "assets/compare/540p-1-quality.webp": "9942698779aca8f883bf0b141691c0f841034205e0074d9e852909998ba272c3",
    "assets/compare/540p-2-ani4k.webp": "2211468c0659926d077d08f8e0280b5d34a8be4c62c22027c65fef7c7781624b",
    "assets/compare/540p-2-anime4k_ul.webp": "91a39fd38ccd9d2ffc1ce45496b115aa08015655670f7f591e7cf9fb2448f2ae",
    "assets/compare/540p-2-anisd.webp": "d27acd85e4ba0011b1bda7b3d8cc81a2f621bd8007feb0aa2366a85f29754cef",
    "assets/compare/540p-2-artcnn.webp": "8d802b95f0f4ae766da809d93545181dc0647b288cc0e6acb1c18c5861455538",
    "assets/compare/540p-2-bilinear.webp": "3cac766fdd4b4f74f62c0ddb19f4f0536787f5adf59ff58bc28e217cc00b4239",
    "assets/compare/540p-2-ewa_lanczossharp.webp": "f0518e7b96e6ab4b0abaf7b65f15ff0e14c44b502df439cb4f69871fd8eeba8f",
    "assets/compare/540p-2-fast.webp": "82a70eac57e84622ec687d91df9ae4b719418237ca03e5a85852ba760010b8b8",
    "assets/compare/540p-2-locator.webp": "08c998f7826a7d4f1eed32f1ea7b67d041e2f8150ee47f06d640ebf4f8e223b1",
    "assets/compare/540p-2-nnedi3.webp": "82adf2716d0a685d3f04e7ab3c993c8574983b6f876b8b29cee67298bd96f797",
    "assets/compare/540p-2-quality.webp": "a92e0de2e3e354956b3ac491bcd20891933ad16097eed453863045162b565a16",
    "assets/compare/540p-3-ani4k.webp": "160dad28375aa63bcf4ac7c376ee1d4e8c23b1a52e1d09b2afc8b5a9d2fab9f2",
    "assets/compare/540p-3-anime4k_ul.webp": "9876eb07ec8dfac3154d30235f90806251d058f54c7b509b823413e3e627be38",
    "assets/compare/540p-3-anisd.webp": "dd4a19b73ff81adc7ce45cb596fa9e52a02ccd52ed3ee0a2ea1ab78e1d8261b1",
    "assets/compare/540p-3-artcnn.webp": "bcfce367f353d44449ecaabd5c442d1f184964247d3f761fdc27209df8a4c9fb",
    "assets/compare/540p-3-bilinear.webp": "ad3c54d087885c101987b2a5f9833fe57cd2e4a02049cf0fb42b8ad4496f3e25",
    "assets/compare/540p-3-ewa_lanczossharp.webp": "fab105eb9d2728f333b395a29cc99f84af774c65597ead1008eb8959c0501963",
    "assets/compare/540p-3-fast.webp": "af62d75931cbb9f630e2588a7a258eb44e3d14200e8d1425fb94ed489fabcd10",
    "assets/compare/540p-3-locator.webp": "625e284baab2e727e39aabbbb65db665c64f98b2c063a5d526a59031e8588b92",
    "assets/compare/540p-3-nnedi3.webp": "f88f15cafec11314b6741b328ef0227d096a86ebcc3e5e1f5ed11914f1c2b9bc",
    "assets/compare/540p-3-quality.webp": "705f56021b3b756c8a95bb881792a299553afed764f8219759cbf8417aa9c314",
    "assets/compare/540p-4-ani4k.webp": "7aababd98369e9ce03a71ff121b26a7b5d04012f84ce572afddbf9dde1ec47d0",
    "assets/compare/540p-4-anime4k_ul.webp": "3534ab35a2381111977654a8fb73fd947e7f70dfc9ccabe1dace80f42e2edbdc",
    "assets/compare/540p-4-anisd.webp": "89b5d3f099092fc6f79740d58e1dd36f6099658c706242b00ff8b98593da8ca8",
    "assets/compare/540p-4-artcnn.webp": "beaf9dca6017a4f3241c92230726d597fe23dc9a0eadc77a0217320b2fb6a9e5",
    "assets/compare/540p-4-bilinear.webp": "98c6cdffde110eed47b938d8f67ae507ea987a43d8d279df9bd9a44d5e88e303",
    "assets/compare/540p-4-ewa_lanczossharp.webp": "74042e5d7ce4bd2106232cfabb66dbeab7d265302719e9685e2500ce1a784c85",
    "assets/compare/540p-4-fast.webp": "a0f12240eabae7c230fe6296c61965cb3a86fcd2e736737fe1a8a2f1d66f6238",
    "assets/compare/540p-4-locator.webp": "013b78996e72912ae2f65da986de1e4f5981ddaae779f4a95941f6cc5ea4a39f",
    "assets/compare/540p-4-nnedi3.webp": "4a4a615d1767bc284bc8c5b5508798cd55d0b199a8236c6e687fbf58d560c286",
    "assets/compare/540p-4-quality.webp": "a5efc2e681a94b50e41a0afd7343f4b2a8ce3494df5e6008cad2db9c08c971e0",
    "assets/compare/540p-5-ani4k.webp": "28413e98d07552b3dd275d8f499945bfeb3cf42476b8eb502a259bec276c2127",
    "assets/compare/540p-5-anime4k_ul.webp": "7ea4e4dbfca257ace5965873430aaaa6e2c162b02d44396c4f6d063b4fb345f2",
    "assets/compare/540p-5-anisd.webp": "b5e643bffb164f8041311a949e6b8a070417ca4cdb6a1812f29a3cf0f680f013",
    "assets/compare/540p-5-artcnn.webp": "500c1a7f2eb8007d3a4bece59a7cc9966db66ab9550f54f8db4ceb208b2364cf",
    "assets/compare/540p-5-bilinear.webp": "906a7de7bd5d17ea90dc6ffa9f4384402eb1dadaa6ac5589b6ccff452056c313",
    "assets/compare/540p-5-ewa_lanczossharp.webp": "9fe26ce87440a0d79d31320f190bf0ada2b4e45c8c52d7ced61f6a06648e1fbd",
    "assets/compare/540p-5-fast.webp": "303a552aebe04d738ff8576cfa543fdf9008cebfa8261fdcbbf1945edff7201e",
    "assets/compare/540p-5-locator.webp": "d8b37f75257c46c15d2c2312a2c8e9facc4dcc0b81c90b5cecdaa8372abf1f85",
    "assets/compare/540p-5-nnedi3.webp": "96563be016f3897d1a5a5a2b7e0fb91e99623390ea964981c51bf7ccb06f8eba",
    "assets/compare/540p-5-quality.webp": "e9cbf0711db6d4dd582399ad872da3bfbf1b0ada802da8a4f443ff77e937c14d",
    "assets/compare/540p-6-ani4k.webp": "de303f820f52a48e301dd82b4113c3a9b6e61682152a155d833084ac13a81f0a",
    "assets/compare/540p-6-anime4k_ul.webp": "b0fa66e75afa77a999a858c6ec4ab3da9b5668d6ef54a1239a51d2d3ff25776f",
    "assets/compare/540p-6-anisd.webp": "554dcee181c750c57798dda5630ff18803e00821a522b7ac6c3d31a5eac29b08",
    "assets/compare/540p-6-artcnn.webp": "3054d474d9967d348538c9822db3daa26b485794a152246ba422654b7986d550",
    "assets/compare/540p-6-bilinear.webp": "d43ab0fd34aaf9336753edb0e2035341ec6b646f950744c3b3a126ddfb7954ed",
    "assets/compare/540p-6-ewa_lanczossharp.webp": "da570505d34216e30125c8844040e3aa4961535e5ea4a0a33bdace24120ba276",
    "assets/compare/540p-6-fast.webp": "e47d4465c2dfbf87f98f9dbf918a06b8fb7dcdaa87de7343091278f67759192c",
    "assets/compare/540p-6-locator.webp": "ed8ad1a4c6a0534a833bbe72f44b5cc3171dd167f3c27a267b672fbd1c18033f",
    "assets/compare/540p-6-nnedi3.webp": "f3ba58046366a989311a31f477653959bca2a6faf3a590cb9cb4f251b5ffd34d",
    "assets/compare/540p-6-quality.webp": "1fad0bde126d22aeb08db101cb36ce386704d79cf85345fce8f07e59b998991f",
    "assets/compare/540p-7-ani4k.webp": "d967d31b173c9775970c9a7f3fdf80314c2a00c30e0c6450631ab9e633dbf186",
    "assets/compare/540p-7-anime4k_ul.webp": "93b0dfaee9561e07c730e8305d46f4c6fe2308fe72dbd0a23dab6634c5d5da20",
    "assets/compare/540p-7-anisd.webp": "ee08ac4460846fd6194b616cb4f5330ad419bb7638b8aa0169427f8ffac9ca14",
    "assets/compare/540p-7-artcnn.webp": "4e6bdb9c6219349a674ba6afa2f654535c6e27e46366424d5efe770fbf047583",
    "assets/compare/540p-7-bilinear.webp": "60b59a2ab130afb22e30263aee433630145287c920cb47c39774cf7306e2447e",
    "assets/compare/540p-7-ewa_lanczossharp.webp": "87d7d26623f2e4c8b70067896929e3f8a1fad54063700e9fda52710520910f6e",
    "assets/compare/540p-7-fast.webp": "44bcca6c419af6f9f8e5261483b3298b85cb559d9dcfeb3633d91b59f31aaa75",
    "assets/compare/540p-7-locator.webp": "b54cbf2f12d2aa7fea6900a1cf040ffe5b7ae458a45dcaed9d165befbf8a3e72",
    "assets/compare/540p-7-nnedi3.webp": "c90d4996580a5efa386518995a33ba22bd6271e86c14f5c01608fa3636af95b5",
    "assets/compare/540p-7-quality.webp": "fad2de8e79243e20626df84a0e88b724a53da634599ff5c1352ac05931a00a18",
    "assets/compare/540p-8-ani4k.webp": "477f44cf0ae29038c4cfeceec4ace4cef754e7f25c16cd251499d4675f5e64e9",
    "assets/compare/540p-8-anime4k_ul.webp": "033871a24ace1b2654a4ec0a00017006a92b5c1a1a9d85e18ea7d63eef6fa291",
    "assets/compare/540p-8-anisd.webp": "a05785f72cf9e54fd8dfdd4e562e0118a595be1696e4ea2cefecac270a1767c8",
    "assets/compare/540p-8-artcnn.webp": "b3fe2dcfb2c870807faf8b818e29ec3184f3c21501f66f7f1df6007bfb6039d2",
    "assets/compare/540p-8-bilinear.webp": "56ea339d01e577ec0e92dd0cfdfaf4c6903640025cc735e6518a8fac50b410b1",
    "assets/compare/540p-8-ewa_lanczossharp.webp": "2db1ed09c282ed49c9cd128efa3e47df2ea1bc7ff0a24e2a3b58922a2063d494",
    "assets/compare/540p-8-fast.webp": "5a01fcbe19a3c800d21f4877649a3e52814485d46b91f08a49114cd039296d1d",
    "assets/compare/540p-8-locator.webp": "af4d2b3f096fec5cae5d3838d4399b00878edfd90db2912a396da1eb7e1fcd57",
    "assets/compare/540p-8-nnedi3.webp": "b7440b6f871d0af067c85386192826b4acad5fc085f97cee2f868f999dec6c5e",
    "assets/compare/540p-8-quality.webp": "f2f46687976da58c80e9ed3919cc049a5ced2bb4e518c2a97940563213e014d6",
    "assets/compare/720p-0-ani4k.webp": "a6d8cc992fe88dce9ed40abb2841161c0ae700f721dab417bcbe3f999f3b0cee",
    "assets/compare/720p-0-anime4k_ul.webp": "16896317cb0c269bb7e3341bfe4f912976a1ac701bc37f21d0bbaf79a35a7667",
    "assets/compare/720p-0-anisd.webp": "7a5f366e9c0725c963cf7f921b927e0bd2b171b53b74b7274c497684696a4413",
    "assets/compare/720p-0-artcnn.webp": "74097efaa356920ea2ac5c92a42deef73ff1b1265a119740f99399bbcead943b",
    "assets/compare/720p-0-bilinear.webp": "6997a7b0fce30bebdfef01f9e9bc776ee85fd92b83bc104ddfbd842396954f04",
    "assets/compare/720p-0-ewa_lanczossharp.webp": "55500e4573c6d04cdc3bd3597f1e7361fa4d0553e1dfce33a4a41cdfb099261a",
    "assets/compare/720p-0-fast.webp": "79f38843923eabf8fb9b86640884a3491aefd25b4b8980c479bdbf8e8c25c069",
    "assets/compare/720p-0-locator.webp": "aea218aaa1ac49fcd36276e6d7881da77d5b66fab6217b1e694623787285ce1b",
    "assets/compare/720p-0-nnedi3.webp": "162562ef62c948f548f8d35a34e611edde6e334aedcd3e89c4c412ab9ecef668",
    "assets/compare/720p-0-quality.webp": "b668290e514a487f0fb7858791ab23b06ca2f7ab9eb21ea691b7ae0fc9ec30c9",
    "assets/compare/720p-1-ani4k.webp": "eef08539babf30cb007ca027d0c8aeaad1790755a968e2558d756b03beee6e9e",
    "assets/compare/720p-1-anime4k_ul.webp": "0f919e45213bde9919e0c18f987154cddeb41ea46a9325e085ab92f6c3da8f2a",
    "assets/compare/720p-1-anisd.webp": "dc2973398b7aab70a8b2d106887eaa3425c571d3ecbc633952e6d1ac4686d89b",
    "assets/compare/720p-1-artcnn.webp": "fc85b2033eec6793acf0b06f2861348320b01d0f6bea8d2e0e741869273ed61b",
    "assets/compare/720p-1-bilinear.webp": "fbdade5de9ca7d7459357986c435506bfd7db45ff2eaa5844957a841aa6046c3",
    "assets/compare/720p-1-ewa_lanczossharp.webp": "a4598d47b449568918b644e442631c584897221a96ef76d6995b931a32f06146",
    "assets/compare/720p-1-fast.webp": "8567cb00e2aafdd96c263647d85cc7ecac6fb809f4b0fa4694815b76a1cb8919",
    "assets/compare/720p-1-locator.webp": "ccf7a0cd890a6cec66d55eec49999151cbb9f831fbf525f1cd0bb2cc81338465",
    "assets/compare/720p-1-nnedi3.webp": "11a6d5fb4773c3ceaa3cc04fa7c3299d2cd3bcceec661f903dd4209c5e3c071b",
    "assets/compare/720p-1-quality.webp": "829cb7cc8b08eb08ca4c49e244f848a4dd8eff4f1aca6c944413247c7095109e",
    "assets/compare/720p-2-ani4k.webp": "cef0a27a72756fdfba27c13ae58ae785106c3a6fd539af0df9856cedea858926",
    "assets/compare/720p-2-anime4k_ul.webp": "404e131ca1043d1315afecaa957814e2fac97f9b97af98a8f32afd1722493c96",
    "assets/compare/720p-2-anisd.webp": "07ba1fb757cba63dc959f8bf953a893c11cfcfebbf88266d42a8ca048019416c",
    "assets/compare/720p-2-artcnn.webp": "3da964c66bca35a7afad1d065cabb51205c8b87fe820f5688a68629e6decd695",
    "assets/compare/720p-2-bilinear.webp": "ffddffbe7fa7b7527f2af2c69c682129e5091da1b259e6419bdec391704e81fc",
    "assets/compare/720p-2-ewa_lanczossharp.webp": "b98ef777ece3e6fc8ddce8a413f8a9f783ec4dd806abf655a9b03aa4c1a03cbd",
    "assets/compare/720p-2-fast.webp": "f5a047cccf2ce02bb26f4b9ed3353c213f10f4518f4c3597f65727e8d7e91506",
    "assets/compare/720p-2-locator.webp": "9d6c8409c4a3f1b59f7f557f0ca0012e258ffe7d51346a04eabd9404adadbe1d",
    "assets/compare/720p-2-nnedi3.webp": "763c24a38e814d3defa4a7e1ed5567e9589124515d5cc6e92f6c141b1009c0c2",
    "assets/compare/720p-2-quality.webp": "aa0a83dfd7c66cb3c542802652ef23fe70a37a5ded1ae7e597010ee31fe83b18",
    "assets/compare/720p-3-ani4k.webp": "346fd54c17c72ed4ddbf87f2d810cd45d2717bc40ddc9373925c110f5d01fc14",
    "assets/compare/720p-3-anime4k_ul.webp": "be06f2a7583cf1bcb372579615e5ad170161edafbdae9c5d193e2c11388594aa",
    "assets/compare/720p-3-anisd.webp": "277a721a734489151d27b953a1bf951871bc79fd917cb36dd1d755134233ba67",
    "assets/compare/720p-3-artcnn.webp": "ec283ca5cde995bcb72d292b0ec3a9e32103be98fde6451115e7363c1abde5f7",
    "assets/compare/720p-3-bilinear.webp": "18133dcd5f480f50c797636dc5b18cdc546a2289b5708d451bfeb2f9106d70d5",
    "assets/compare/720p-3-ewa_lanczossharp.webp": "3600efdec91bf819ef5a08319696e6ea1096f3fbdacb78f012c1fcfc585ac3b0",
    "assets/compare/720p-3-fast.webp": "308068310f0fd6c3242840bf571441ad9f7f9efa1d447edb525b450829349d5f",
    "assets/compare/720p-3-locator.webp": "649a51433a178e1fb38d9c7a503d3e6c73246a22042bde6227503f688d6ef046",
    "assets/compare/720p-3-nnedi3.webp": "1583c827cf86cabf8cf34b3246dc976ed0cc2a9642db435d507c870198fff203",
    "assets/compare/720p-3-quality.webp": "ecdec02f0c3fbbca4fd47850bdfa181162933365f23add32144fd0d077c2f929",
    "assets/compare/720p-4-ani4k.webp": "2817a8655d529cc97664e2a419f9d7d2c549cf9c95e5f02d63248bbe57d12c5c",
    "assets/compare/720p-4-anime4k_ul.webp": "f9cacad5167c7d33bbe1725d4473d54e15a380350648d10aebb592811d35be60",
    "assets/compare/720p-4-anisd.webp": "1fc63aed49112eaf1dbfa70ce9b13c408479e77c2d05a96589374ed3cad1a75c",
    "assets/compare/720p-4-artcnn.webp": "ddc031bb400b5020ab016a91903d0aa32808ff504a83923fa4111734776743ff",
    "assets/compare/720p-4-bilinear.webp": "f1207b44941fa81ce9ff0b5c18a3e6b426fc97e9e20825bcc3f70e6a1127cb7b",
    "assets/compare/720p-4-ewa_lanczossharp.webp": "e9fa2bc1cbd613f1d4e0c7297b6067c8e0a1db7b25994cd820aa3153d67659d8",
    "assets/compare/720p-4-fast.webp": "c271b441bc8cd987c66b2f4cf0ccba8a7342a2661dcb563828f55e3bfec50463",
    "assets/compare/720p-4-locator.webp": "096cc6aeddf6068f3843a4fce1d2ca7d858cad031f3f705061b00aa134d09e73",
    "assets/compare/720p-4-nnedi3.webp": "ef877fed87e8e19cd45316363d41c65b60476bfed32207cfb9ad3d274437d356",
    "assets/compare/720p-4-quality.webp": "07676f5ac84cfcfb06dc9c9216b23b1898498ade48e1ad27ebac0efafe77d346",
    "assets/compare/720p-5-ani4k.webp": "5740c9f8758895038b2adb03746ce888eeeb5208a83622767bbe236f61d1c7c5",
    "assets/compare/720p-5-anime4k_ul.webp": "5b6b9a46b399d94d67e4f089385ff095a2b7342fdece5d70adfdc6b5da9b3180",
    "assets/compare/720p-5-anisd.webp": "e11be2fa1f8f9002a07bf29e200dd2b9e44df99f65719b44b17b01da5d08cb7c",
    "assets/compare/720p-5-artcnn.webp": "3abf8608c2d3b16dc9c49c043a5e0536c6dce80e435fc4c8caa254e727aed299",
    "assets/compare/720p-5-bilinear.webp": "f7024116c236836d0e6f02f292bf474f0f54c44c4386e32fe36e37266dbd0e86",
    "assets/compare/720p-5-ewa_lanczossharp.webp": "b330329f9866771373e7a5711cb1456efe19e528b1051a92d41a7e172e03d93b",
    "assets/compare/720p-5-fast.webp": "27e13458be205200b48e0edad9e3201bcb6e3381d018cc1f74daa6a877ed2127",
    "assets/compare/720p-5-locator.webp": "3761ee0399bab2c490f3b03acf71d6e5bc7d90f8a18468eb06683d3e896b9be6",
    "assets/compare/720p-5-nnedi3.webp": "67700d0dc309ad022c5d9ae0f605a7cfbe72caaa29f26a7458c032e310ddb006",
    "assets/compare/720p-5-quality.webp": "50d711a4678548a79d16563b589786adddcf3324d08ea7958052a2d054ee26e2",
    "assets/compare/0-ani4k.webp": "3e0ed5cf7c48d4eab8413ed8e38c2da2d4225ae381ac37f0258e062430436324",
    "assets/compare/0-anime4k_ul.webp": "2f61b4381caeafb24ea90d14fbc9e5a23a909d2787068d022d75ca905b247077",
    "assets/compare/0-anisd.webp": "3b6629fd9d8eeea1f286ed315a63ee033dbeb07f1d7e259fb04495a8cbb854cb",
    "assets/compare/0-artcnn.webp": "15c28c157a9fa51eaf94dd2c46ae6218b408fa980f16602495f445d25e489105",
    "assets/compare/0-bilinear.webp": "73f574d13ff61a9d34dc96b3458108e47e24bea05d75e135ce2dc0861a0af93c",
    "assets/compare/0-ewa_lanczossharp.webp": "f62eea457f3f7f0155e7125e7d10d79e4cdec620cb5ae08d0cd9c75c6895260c",
    "assets/compare/0-fast.webp": "ed136734a91a77439c13e459f7295464a8af440c7e4b5bb65cee33efc51971bb",
    "assets/compare/0-locator.webp": "e0686f6c8e3c2b98a4ff7e16e99010988b518af7246dc0fa42f816fb26269c00",
    "assets/compare/0-nnedi3.webp": "7502acd5d29ca7ebc17d815861639e5b4d02ee5f84818af305750b35f7a543db",
    "assets/compare/0-quality.webp": "ceaa69ee96287bd13a3fa6a367b493f62dffcf22adf02ecb5407dd99b6c9604c",
    "assets/compare/1-ani4k.webp": "3939c83b0910ddf8b857dc6d41e5a9df25eeb5a148e762b367d13da863bde18e",
    "assets/compare/1-anime4k_ul.webp": "3406a9e1201221b1c77bbc5dd1cbedc7a6a98430d4d56436898a07cea6af85cb",
    "assets/compare/1-anisd.webp": "80c6d556ccaf17c21d11200700f745266b5e6bc446a9d444e930a70b64544d70",
    "assets/compare/1-artcnn.webp": "d71c5c9558fae7547b1d80063ade16590248e23fb9677b28e6794bfe821452d7",
    "assets/compare/1-bilinear.webp": "c9e286b63d2934b30690e21ebce1c87eed6fedfe00f20220661ff6a5c470a680",
    "assets/compare/1-ewa_lanczossharp.webp": "56df5b048b334d3bebee7431b1e57886eb6641045296c2d421af305db0ef42b3",
    "assets/compare/1-fast.webp": "58defb010ba8ceb30bc5b44ab355acc36b8653e7e658f8323af1e80ad04cc3ef",
    "assets/compare/1-locator.webp": "65c10de2dcc3f746e213cc3d0e5b23df66ce939eac3841f7964d73c64e580ad7",
    "assets/compare/1-nnedi3.webp": "897b24f06e7d342848c7f36c51fdb29ec4148d94458b6cd57cdb9ddb54286104",
    "assets/compare/1-quality.webp": "3715c1160a8cb45ffd8528a503a2b108cb5254594798fe9b48a07b8488d53f72",
    "assets/compare/2-ani4k.webp": "6cb69a4c01740675d808810febc9610cb1bcf7989c0e49415ca23390296627a6",
    "assets/compare/2-anime4k_ul.webp": "d7aef8621cfd2de2276e16b238dd4437ef7dae61efb44a26e299290806110812",
    "assets/compare/2-anisd.webp": "93ff6f117a8c60c69b551251206d459ad7a34ab7af6a942963c44889bb865892",
    "assets/compare/2-artcnn.webp": "b8e0d4665fbcc32e650f815258b534f4333e328e8ac69c79a1f3b6538efb70c1",
    "assets/compare/2-bilinear.webp": "9e5ee60ea5ba50be73926b0d78302492a2f110464e8bcf2e0d4a579a0690f3e5",
    "assets/compare/2-ewa_lanczossharp.webp": "51a2ac550c1a1e4919278c37ebfd18ad58d043af8738512f5f1554f1f254e256",
    "assets/compare/2-fast.webp": "07d333c6f52806dfefa160fcb8a42307d6bd2e9b814b17c13e347b985c885cd9",
    "assets/compare/2-locator.webp": "f64edd082362984c85b11558e6c81320fa865fa819a2851b7cb55e002c31d1e2",
    "assets/compare/2-nnedi3.webp": "9dd29b6a426bd656eb26111ed02fd1c0938fa7f9e0a264f002cab9d4542feedf",
    "assets/compare/2-quality.webp": "fc359632e2b414a8114a5fb2d01cf9ff76df007b50581d3fee2607204756e0a0",
    "assets/compare/3-ani4k.webp": "b3a58166f3dd37cad84b971475b28e85726cf82949db5c9c4aa9e2e678d40e1b",
    "assets/compare/3-anime4k_ul.webp": "d5c20109e5be76b4af3e549147500422337f5e17d570fbd1358a37865476bc4d",
    "assets/compare/3-anisd.webp": "5cee6f1086370220d33ac1178a4aa6383208a225e9df4c484b7bf73ad0c8e460",
    "assets/compare/3-artcnn.webp": "18986263a2ba5763748d424ebd5b93a89b30c66ea8f027f68673ab336fc2be34",
    "assets/compare/3-bilinear.webp": "1280f1c17679c88b2a800a9c0df483dd3cd003c4a947ddd5d9d991edf60df39d",
    "assets/compare/3-ewa_lanczossharp.webp": "c46a9a5a44ca446995b7c3b68760df3f4ebe8558ea7fcc0fec0feb01c9d52d65",
    "assets/compare/3-fast.webp": "c91ed6859bfa39e8ac1dd51e6a10b857f6ad163a05f76e905c1d1048aa2fce55",
    "assets/compare/3-locator.webp": "8cb64a56327e2ac271673486603d4befe3bb2ebedefd5af5dc882865c8f75fab",
    "assets/compare/3-nnedi3.webp": "abb8f7983db40ceeb6395b1a1cdfab88171b7634e62bb5b18966df5745283451",
    "assets/compare/3-quality.webp": "93f4086c08567317b2dc65a63c59ede83328e3c688bb1fe2c013ac1700f6c03e",
    "assets/compare/4-ani4k.webp": "3d356d3d98920b1f1d206c067ef1ed8579dd5fd58003802ddb022186998e4c75",
    "assets/compare/4-anime4k_ul.webp": "a406e5df8fb5c6a18e48adef6eeb64726d180e73fad3206d506d36e47435cd54",
    "assets/compare/4-anisd.webp": "43a05f26e5e2e6683fdfe2c4492a235c7950e146704bf272a3e5a0dda8f7abe3",
    "assets/compare/4-artcnn.webp": "677e29a15dca19af2834b2b25f37d7b427bb7d10a24fd27695328169b64e38c0",
    "assets/compare/4-bilinear.webp": "782c03bcc26a74323bee8de43cb6781bbc880a42a11140789dd0b6ad7ce3e51a",
    "assets/compare/4-ewa_lanczossharp.webp": "33fd7e9c600f9bcadd3ed6e001761f420f6ab21d37047683dae44ee3a7af129c",
    "assets/compare/4-fast.webp": "ea4174ce230b8f201ea1007d3f7fd94f0f09fe098e9e468809aa219aad725378",
    "assets/compare/4-locator.webp": "620f496f7794e0f519dd577d74fa86f071bc725cf2f523be87d7d06b27a60678",
    "assets/compare/4-nnedi3.webp": "c2289553b82775e9892633ed211aa0dd3dced28439f2dcffbcb2090de55d05de",
    "assets/compare/4-quality.webp": "14d61e742077ec70f447999692a7a9e1865e693a85f66b84d19bc1669b73d644",
    "assets/compare/5-ani4k.webp": "ab5b76fc6df77d4124f0c81184d9a1dbb2714d8c4b4e62bf00460ee4be5d4cbd",
    "assets/compare/5-anime4k_ul.webp": "a5ba64887b544f834452931866826134957a6484bdbf662eb1d283174fd0c622",
    "assets/compare/5-anisd.webp": "83204ddd38f5684f48fecb66cc98a9e2fd48214fb43c96bdf5acd086d1a54693",
    "assets/compare/5-artcnn.webp": "b501805641c62e1f6ef55fd92004951fdd6f7ba2dfa9f2f7b437df70f0cac19e",
    "assets/compare/5-bilinear.webp": "d180dedbbe234928cf1ab7ff8b27e627385bddd2f39d8a9f1807c654fc8818e0",
    "assets/compare/5-ewa_lanczossharp.webp": "50724f15979c27cc095584973e743c17c368b9026a230bbbe3c44147182dd757",
    "assets/compare/5-fast.webp": "4bd57b6fd12a6722079dc39b95cff1cedd5db4586c1b7cd76e7351dcae23282c",
    "assets/compare/5-locator.webp": "acd68b248b329579a2daa3cb3ef5cad007158deda77930d026d41ea864f37d14",
    "assets/compare/5-nnedi3.webp": "e57ff534d1d91fa036e370c961fd556b555972013658708714da7e4e394eac40",
    "assets/compare/5-quality.webp": "d2ddca52d3956447c04da0eda5029d088c8b99f003e32d7e3dcc1efe19eff1e6",
    "assets/compare/6-ani4k.webp": "dc4c940b1d472882ef999db7b85e0c55c5abad6965311fc1f73996a4b0645428",
    "assets/compare/6-anime4k_ul.webp": "dd1af6b21b5fbe90171b26dd43985969f6e43a4903454aea0c3ddf4076cc5848",
    "assets/compare/6-anisd.webp": "2e89ecfed338890cd3e8f13a4fd94693cf8b1e5a204a8d86ae257c38350403ae",
    "assets/compare/6-artcnn.webp": "58b8ee1f14c0a0e70a0093965d1f28ff604eefbe98431f278d2ff31cdc3bda80",
    "assets/compare/6-bilinear.webp": "53b940edfd6439739532e409ccd9bc5a78d6a0073092de0f87cd16eea4df3fa5",
    "assets/compare/6-ewa_lanczossharp.webp": "773833689246f92b0ddb805b8d44ad1cd2f3aa58e60c3930fe57368c913a7165",
    "assets/compare/6-fast.webp": "85fa84de7589ef8b876e2c55dfaa1406eeece78d71e4569c4d0e7b4aeec2cc0f",
    "assets/compare/6-locator.webp": "c32a1cc68d07807931b28bdad1efb69f35fbc7c57a54b0ea581d20d891d0891a",
    "assets/compare/6-nnedi3.webp": "bf3bd0f230fc4f3a974e8801c4fedc13c134c3de0eca30b829db10dc175b7e61",
    "assets/compare/6-quality.webp": "03453a21dd673d1b57a360f01a2448f01522f07bd7a6ea85fdce43fffa60deac",
    "assets/compare/7-ani4k.webp": "94f2ece3b9e8b075a4936d5473457c92e16c24942f8c5a2219bcb8b62015278d",
    "assets/compare/7-anime4k_ul.webp": "8241b7a1dc69f0be84a261e716c6a4d99b99b1a2c8414b7c74b6f84000471a20",
    "assets/compare/7-anisd.webp": "f5b3241b1ea5ba0af4a220c6d136d4d65c28b539e58b43af2f14a603c7c289f4",
    "assets/compare/7-artcnn.webp": "2d0c760f9e93d86ac770b347bd1ceea49f5438bf200d1c5f51c5bbb5ed5080d9",
    "assets/compare/7-bilinear.webp": "bf9134079ac7fb0961a01f7f84661bba31f76c3a0d4b4f45c792a1c48d671e5c",
    "assets/compare/7-ewa_lanczossharp.webp": "cf5f9255034e06afb6a8ef0edf0ca520408c37491d38c210f494fe59e1a3a0be",
    "assets/compare/7-fast.webp": "8a5dca5611691ce1892501134d748f7e2815360bcb8490ff8019a90a85467b7d",
    "assets/compare/7-locator.webp": "a40d584b733dc3f64b23309a4228ad976a0c87ca07669d8aed4be602e04606a9",
    "assets/compare/7-nnedi3.webp": "56515d1e486cc11e4410e78fef67629708c3ba68d49d686dd62f1adbce3c9745",
    "assets/compare/7-quality.webp": "3b86a7af927e8a994bc68ae63af2792b502341b1ba5f634d6a9f8d9f0bcb65f6",
    "assets/compare/8-ani4k.webp": "796be439e806bb568c08b371d44f4b0dca10467b84f5a0547a4b63af583e9de1",
    "assets/compare/8-anime4k_ul.webp": "ddf3bcce90efab972f57e5002541d0f1099ca6755dedec4ff5e3e8c98ff3ae49",
    "assets/compare/8-anisd.webp": "e5e2f5c940392c6485aacbd82ea0319b3b3ba05e1b8af0c7905db3d60018f130",
    "assets/compare/8-artcnn.webp": "1d0607b0ac78da8245f786c62ba2812c2b244d65f633948b73f20ccd8f95a007",
    "assets/compare/8-bilinear.webp": "046f4790b37e6d6ac34ced9bcc0063ba3dbbe1c679ea23e9aefe0004ec110d5a",
    "assets/compare/8-ewa_lanczossharp.webp": "48aad8d66e1c0627fd7384a2fdb388724862f3155bcb7f8a3e14e0a3d2b5e688",
    "assets/compare/8-fast.webp": "7cfb8e45a8bbac3befdef6136d61a2199b08451c7f0235201982a1e9f21a9eb8",
    "assets/compare/8-locator.webp": "287385fecd8a15f2f3d64c9e05d4cedaaa475085a326c9bf96010f89b916005e",
    "assets/compare/8-nnedi3.webp": "3e4535678c8660fd1592e53c35eff7fed0342ad8a60f3cea1da632b01eef3896",
    "assets/compare/8-quality.webp": "8de8c5a72f043d0783f99c84c81747664e7eb7d80fd1b79daef50825576ff93a",
    "assets/lpips.png": "e11355606f3248ac3e1222504f2d63a1bf4734cfcb605c68f58723c0955a35a7",
    "assets/lpips.zh-TW.png": "2ea0b2f481df29912466646b59ded6c5471672a1e0d9c7bfb57bf33a9b1de9c6",
    "assets/psnr.png": "a4c8d3a4e25a93dd8310201e09a92868e5a19a45935c059db8e27b94e0092a48",
    "assets/psnr.zh-TW.png": "27d010105dd01f2badcc8bc7add7e30525560d41e52abb3784570b84d5165f9b",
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
