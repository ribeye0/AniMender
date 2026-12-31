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
    "assets/flare-4k-bilinear.png": "e5e14d1ab6bf073d395f2aa1b73299775e2f1973da09700daf8ced4bc1228e1d",
    "assets/flare-4k-quality.png": "8725e3eaeda7c6ef11728c210055264ba4a5dbec1d3b127fca8c29792848accd",
    "assets/fringe-4k-bilinear.png": "3918a1061031220feb1331693031e05ad79340e9371a193121f20663fbbd98bf",
    "assets/fringe-4k-quality.png": "59fece00ba882e7db037b4b9929894ac63d1e14b5ee26422c4165bc1d90c2654",
    "assets/witch-4k-bilinear.png": "6673c02edf914533863549da1580df1b64fb97d9b54bf9d87fcc5f9a518e6863",
    "assets/witch-4k-quality.png": "5612b319e5827a6b95cfd8939077ddf2b8b30344558dfa77b4d5e3f289b24560",
    "assets/bangs.png": "2bc7b95ff6cc0ce87cf39fe9e6f6a559fa22ca780356309ab2e9cc2535dbd2c1",
    "assets/ashen.png": "37d39484ef8dba137fd4b4181bcb3d17b0fdd9e0c5f9ba14905677333343a43e",
    "assets/compare/360p-0-ani4k.webp": "f478030b430e375b939e641f073a765d13673bebb564aba8a30d090015d35f27",
    "assets/compare/360p-0-anime4k_ul.webp": "e3403bb3dc9f4f62b38a5cef34131df826ea5c940d0b0194294a2d3c02ae7857",
    "assets/compare/360p-0-anisd.webp": "c9d9c8013f08528cc9e054b1993448067599aace1a2558abe9e4e435ab7c4149",
    "assets/compare/360p-0-artcnn.webp": "7a9fb393217fb79fa1d18d03db651cc903a4a85372d491172b6bbca40af33ccf",
    "assets/compare/360p-0-bilinear.webp": "c296003a303a2df455fb0f11a227ef23e0c6486ebcc587f2a44d1c8204182c8d",
    "assets/compare/360p-0-ewa_lanczossharp.webp": "be741074aeb99b9c01257e517781b46e7fcdfe69b90f88c3361280ce0d917d20",
    "assets/compare/360p-0-fast.webp": "8e61ee46e450b0ef1f11da5933289e10657be53f0a61bd2fcc938b4d70c7d589",
    "assets/compare/360p-0-locator.webp": "ae3f7f640ef84990634cdf3f40addf336a98978fdb9d78b111ab0e4752eb1fd9",
    "assets/compare/360p-0-nnedi3.webp": "37918b57c77ab3df94f954930072bc93363938b8f85808ef9192bd8d9e107e16",
    "assets/compare/360p-0-quality.webp": "8331b1757e1c9592990cf57d85e9aefd74dc3eceb7903f609248aa500ce80b84",
    "assets/compare/360p-1-ani4k.webp": "0e9801134b531b170aa6eb0b169a20e935b514168265327cd8e1b4953b83f83b",
    "assets/compare/360p-1-anime4k_ul.webp": "b99a9409fad8114ba52e14c49f0ec0b4e568b30381068d86e0d3c2e55076bf23",
    "assets/compare/360p-1-anisd.webp": "e369368f75bf375c7ef3f277576ae8a030c40e7fe8e801ea1bf09d17f19967a9",
    "assets/compare/360p-1-artcnn.webp": "53aae48bbc82d77829d124925b0fe0307bddee10d27b1547fc0bc756e2884a6a",
    "assets/compare/360p-1-bilinear.webp": "d578d6eebf5a14f77816828451fe0c9dc06e61354dde9dc057ce7b51296b52dc",
    "assets/compare/360p-1-ewa_lanczossharp.webp": "c3fdc0abc8640d36b912c01b2dda66f572d46df285dbd4f16db8f74ada4ca0f9",
    "assets/compare/360p-1-fast.webp": "455b94ec9b68f20f42de2e0cab923f0d73b7cdd4ea17e55e8467c351ccbd63ac",
    "assets/compare/360p-1-locator.webp": "4e5227d759de396ec134f1bf82484f1cd25368570e9ed19e094a1a508d7a5e0a",
    "assets/compare/360p-1-nnedi3.webp": "137c84b4171d8a0691618cc18e76b272adc4906666b1b929a8c4637434b0ca23",
    "assets/compare/360p-1-quality.webp": "ccdf53c2e760dba02b8e41a1e0300cbefa349046dc4e2d302849e1ac0a151da7",
    "assets/compare/360p-2-ani4k.webp": "764548e323738c839cfd680a8aa8ffe8dc0ad3b5317fa623e8abaf1b3c92531d",
    "assets/compare/360p-2-anime4k_ul.webp": "205e10e855f2f3ccfeba49f2b996e9d61b4df49ead915450d31c055d46582594",
    "assets/compare/360p-2-anisd.webp": "f9450402e7ce0c0a1c5f8b851e5823f481c496b87c38163d67b32f4bd351be90",
    "assets/compare/360p-2-artcnn.webp": "6270bbe72980193fff4894990c98e3367dc99bcd286f904a20463a5bb59cd44b",
    "assets/compare/360p-2-bilinear.webp": "f0cb19fd28c7725643a00ff80d08a377c0b2bca1c04810f9452accd1a53258a1",
    "assets/compare/360p-2-ewa_lanczossharp.webp": "1551404d44438d98f82330cddd134687b68109cecf1e9dd0f9214e95626c1d0f",
    "assets/compare/360p-2-fast.webp": "ad3240bca7f41eb526a62f3ffa6d9767bbe8b0b7460c8ff365ae3bdb77f77bfa",
    "assets/compare/360p-2-locator.webp": "dc65bb55e1caad2da4c30048fd32e7c667d7664da3561695eadb92b130050df1",
    "assets/compare/360p-2-nnedi3.webp": "213eacacb31fe9ff59c2eba70ff8d7bb9e053ad5d2c42fd80173ff590dc2bc9c",
    "assets/compare/360p-2-quality.webp": "b96c09beb5a0bb321eb230ae515081bacce0e543c08a2b4f0522f14d6475be47",
    "assets/compare/360p-3-ani4k.webp": "2316c38088b7250fe3c428eea1cedbd3d363120a5aa4ef65634042d34c06eb0d",
    "assets/compare/360p-3-anime4k_ul.webp": "88946ca14c567cd29b69f8183908386c6b95ab62b643f269127535efa0d90516",
    "assets/compare/360p-3-anisd.webp": "9c74bb62ec296a4c51f4b67ebb9682a18272b9a8ce0e8532fb8c18433911c778",
    "assets/compare/360p-3-artcnn.webp": "58cdab5931656282a41899ac29fff911978cc97e0b0394d1166dc7c8cfd18b92",
    "assets/compare/360p-3-bilinear.webp": "f7b18ffbc8092751ee3a658f532bcbe4820fc9b46665243a402896f321bdffeb",
    "assets/compare/360p-3-ewa_lanczossharp.webp": "51746bae4095a6eea1c38e28ef12d98fe4fbecd0dc0f11aff4375ff1336093ba",
    "assets/compare/360p-3-fast.webp": "9001141e57e6a5b58034a918c5e56ce8b3c783cc6dc4b1db2367fc0ae3f4ce57",
    "assets/compare/360p-3-locator.webp": "a3433f107137ecb5c1ebc8ed7d9d7b7e485e0433f1650feab4bfb29c786b67e6",
    "assets/compare/360p-3-nnedi3.webp": "4bd7cfc8d6de883edb29a6b13722ab42e5aedf0c2500f961c6bb5e6fb7320810",
    "assets/compare/360p-3-quality.webp": "f4c6ed84e365862a2be073c4480388af865b04431fd66c62a63a6ee2d0aa4a2c",
    "assets/compare/360p-4-ani4k.webp": "734c271ca94ca1234b51377bf812179e5221cd47a39a86098d2e195e54cc9fea",
    "assets/compare/360p-4-anime4k_ul.webp": "4797ff08ad81dbad4fd7e8eead445460b86c24130de16347248b6a6f91d6d47e",
    "assets/compare/360p-4-anisd.webp": "3b77407bdf23b37b9fce37b6ec7503a593d61151fe99629539ee3fcc3baec145",
    "assets/compare/360p-4-artcnn.webp": "554ff5eaab1beb1c89bc86dc5cf097464183d071ce62e9240d867a4565e030c4",
    "assets/compare/360p-4-bilinear.webp": "6b6f592bdeb4eeccb717a8af894b35e57bd7922c142e9f3ceef76ea4a41a99ed",
    "assets/compare/360p-4-ewa_lanczossharp.webp": "9201d79a646ea6daf5f43e92a657f371a1d40083a8a95ac655b9573906dce3fd",
    "assets/compare/360p-4-fast.webp": "df1d58dd76d9a059e347fa86ec74f7e7045e2bb245eae4ef192525c8d6be12cd",
    "assets/compare/360p-4-locator.webp": "0b998c0aa5151a489a4a79a2669b1cf43a02ddbbec0c1fac996258ae9dfded42",
    "assets/compare/360p-4-nnedi3.webp": "3944a689ce2b226a40417cef44c387533a0d5c6677b77d3a36732a5eb07c650f",
    "assets/compare/360p-4-quality.webp": "5377a26c355919753627d5cab8756dbee9088b6c7781b4c660866fec2e979615",
    "assets/compare/360p-5-ani4k.webp": "372fbbe060937eb87b66ba3177a3e5e3eeed0548cff0ce75c29b0e030c9720a5",
    "assets/compare/360p-5-anime4k_ul.webp": "647b84fc1e21c80de7a92d55ee998adb059d7f1f268576ff44ceaebb5bc265ed",
    "assets/compare/360p-5-anisd.webp": "941f4b15dfdf9a4bac380a68b8d257b188377b63a6dc7b928aee74df5d97ad42",
    "assets/compare/360p-5-artcnn.webp": "6fc3c117d1f62aef745c0f408bc67c8074ffe7b0ef4f0079e12d3925d6af0955",
    "assets/compare/360p-5-bilinear.webp": "1fc2b001760c0adca4b4e21ab4815f936d806196d69e2de8d99d73ee725335ca",
    "assets/compare/360p-5-ewa_lanczossharp.webp": "cd59b5d12cc368ccc5106df62b5399a9bdbd4bbbc0840dfbc1fd100077e49981",
    "assets/compare/360p-5-fast.webp": "7f28dafefa4afc236578e0e4fb5c1022cd2c000cc948bea39b884fe4d8951346",
    "assets/compare/360p-5-locator.webp": "3a6e9037a7a3ddf7aca1f0d07ba3de811aad9b2eb2d0e09411f225a0e0d2f16a",
    "assets/compare/360p-5-nnedi3.webp": "b1582f6e821696d75a4a97679932db8b1bfdea003de191dd160cd4a686651286",
    "assets/compare/360p-5-quality.webp": "e3550f973beac5d39adc5cae955138d283369b070e2675699c65a6a188190045",
    "assets/compare/360p-6-ani4k.webp": "e389a77730f8422718084cbb34cdd9e7ea6ffa7e3ecd64f35bc327261804002e",
    "assets/compare/360p-6-anime4k_ul.webp": "e4a7eef567dfa6b28a9392efd37b4688835f2c3502bb3411414757d034881efd",
    "assets/compare/360p-6-anisd.webp": "31dabfad2b7173781d261e3b409f789ea92824ebe3655de05e852d846895c284",
    "assets/compare/360p-6-artcnn.webp": "f19193b653c04e534d6701a7d52f46b2a854483a197cc82d504c23e8de49cc3f",
    "assets/compare/360p-6-bilinear.webp": "814094240b460df7bf32d5e84fb8e802d062b9934ced0a8e53ce861bc89839e3",
    "assets/compare/360p-6-ewa_lanczossharp.webp": "40c3cd203d65aef6b03c86271ccf04c5e9e798ebb452ad3295778dd49fee15eb",
    "assets/compare/360p-6-fast.webp": "dbe91dae36d399c44a9405607545e1b44cf1f9109509376016d7f3628dbc98d5",
    "assets/compare/360p-6-locator.webp": "7dd249995171e9b8fcd927992e2583990195c4ef4b262cf8acb1fd46008acab7",
    "assets/compare/360p-6-nnedi3.webp": "2b6d47bcb7d9efc041a1b8eb1ceb483c3d5425588121b18a68548d0895709c04",
    "assets/compare/360p-6-quality.webp": "23f39a90cfa41cb3226fd7d7aa8339945654a79e397ec2d60dfa4d5b3ad37a4c",
    "assets/compare/360p-7-ani4k.webp": "919b581fd17e516e0d3f8588a72387c4b98a0193d91ca3a49a280815dfe22dd6",
    "assets/compare/360p-7-anime4k_ul.webp": "44755ea91cf3668d055b7979f9eda43ecdf6090b4b9a03856f5223d94e19af49",
    "assets/compare/360p-7-anisd.webp": "3946afa150518259046355df828e93c5420393f2759d42cee5a6bcb7bcb9c169",
    "assets/compare/360p-7-artcnn.webp": "039c50bd8af71387c087a7a2b7dbe25e1ee406bfaf74736fcbb79926baf95cf8",
    "assets/compare/360p-7-bilinear.webp": "9d8200935622fd5884a034489908f811f0914830c8090a479a754865373dc873",
    "assets/compare/360p-7-ewa_lanczossharp.webp": "7b38f7c63efc72f21bc4cbc37af1867d6dc55a256f02898f49de3b4c92c54702",
    "assets/compare/360p-7-fast.webp": "05bd80e0d631b376f0b83bb9734c3ac129c34d3c15a4ac30338b2304a627de66",
    "assets/compare/360p-7-locator.webp": "9cfa0a3f42bae9f13136db965555bb091c596a8c71d5bbe075e96f6cf448981f",
    "assets/compare/360p-7-nnedi3.webp": "f6f63143c1f7966529688b12e8c361760a65f656675e485d5f66a641472e0921",
    "assets/compare/360p-7-quality.webp": "4b839c0b242cb41feff521f11023c0273c1c1a243cd2c63b17d583ff88c48b7b",
    "assets/compare/360p-8-ani4k.webp": "0d0de0449c97f88e51f9a27c1db954cdc31dcced26585cdbab9f0b7f459387a4",
    "assets/compare/360p-8-anime4k_ul.webp": "0c290bb02e0ece1deeb52e6877cf75807a7d437d5e9653e9153bbe305b89c197",
    "assets/compare/360p-8-anisd.webp": "0cc8532c7e32b29813634d2a2474775e863d0cb74f298b52aa9df069a49bb490",
    "assets/compare/360p-8-artcnn.webp": "7ec0db403e7af7d80f5a3d696876dd25be09d7f2c84dfb5b740152386caa49a7",
    "assets/compare/360p-8-bilinear.webp": "8d9c33dde71c28206b66ab75d056a8b065571616f4d60944b204a56469c2db54",
    "assets/compare/360p-8-ewa_lanczossharp.webp": "5d3096d912efbf1e77f9f04ed2114771a5c76aa4ff92a897c540953c6443172f",
    "assets/compare/360p-8-fast.webp": "0cbe86be9047b00477375f62e4977c28be75c9289d69df7e91dc3271194362b1",
    "assets/compare/360p-8-locator.webp": "708ee5b1707cfe6fa44e3f204bce4721ff90fd9c47955e71dd39c7f251bf60dc",
    "assets/compare/360p-8-nnedi3.webp": "3d17690bfe275f6a7a60249abebce086a6c768df3c75bc6faed79522f454d06a",
    "assets/compare/360p-8-quality.webp": "c2d07885d80e8eb0a09e996c1235c7a80b314570cf50f0cc3cbfdc79ce1bbe9d",
    "assets/compare/540p-0-ani4k.webp": "fa80a41b2ca0adcc9acd55c9f57c245735fca2c389ed0245221c489d50cf08cb",
    "assets/compare/540p-0-anime4k_ul.webp": "1cda02a68737f0a5eadac31c639c4f3721a077eb1f611afad2f3bc44244fc2ca",
    "assets/compare/540p-0-anisd.webp": "c081034b45d13e62e5ea1b60c23933f911868b09afbb4c7723abd883d6f1cdf9",
    "assets/compare/540p-0-artcnn.webp": "19b9d39139d5b6e9a576cb4fd1f7b5722f3b1e05a5d61ca7e2252315b8e61bb6",
    "assets/compare/540p-0-bilinear.webp": "8ab13e55219b82666edbdc0d8894f5f6409a851c653a61b5a748bcfed458a90d",
    "assets/compare/540p-0-ewa_lanczossharp.webp": "71a5aef0be91b335cb4a6b23a31a3392f07645680b9a25ef5db88c05801d0cae",
    "assets/compare/540p-0-fast.webp": "0c392dd3a58e2548b107b3e07771958461fd500302395b81b9091938a534b268",
    "assets/compare/540p-0-locator.webp": "10a590cf0960ac4873b4188ccc054a03614205f638bc924f7de8a0dc8586cee5",
    "assets/compare/540p-0-nnedi3.webp": "68eef352cc693b8228e5851ae4b13bc7cc12327c2fd4b61ba7ef1d0ec8034418",
    "assets/compare/540p-0-quality.webp": "f6c70b38dffa3c0d0cdd32e627c2d94682a8f056dadead5c6799a36ae4a2a136",
    "assets/compare/540p-1-ani4k.webp": "c7f41a06074fb050262dfb9f173e3b98548b59214fcdfd69170988825d92139d",
    "assets/compare/540p-1-anime4k_ul.webp": "25d23ad00511aa16d4b0ac3c52e44a55f8920efcade833295ffbb23fdd2aec37",
    "assets/compare/540p-1-anisd.webp": "e6f73af0d694e294113afc8bd0f0d15eaf71807484316cda06a5fe0862b7ea55",
    "assets/compare/540p-1-artcnn.webp": "a48cdaab2a4235d1835dff8b167e9fb7f06d4c6a92e96987dec8c4756735169d",
    "assets/compare/540p-1-bilinear.webp": "86b7662b406c7eac89c1a3eb3a0ae72041b6a89b4b7b4dce6fc3bda86bf688d0",
    "assets/compare/540p-1-ewa_lanczossharp.webp": "55686eac9047c884b5694a87a54b10cb4a5152abe005c8137cc03d3c2ea848b8",
    "assets/compare/540p-1-fast.webp": "058177631a51414a3141478ff34b4eb12839a8299da62068f7d474b9b9339f05",
    "assets/compare/540p-1-locator.webp": "18399c89ca7c10b7fffbf8a9c173ae0f94f12b3e2f360429502ec3877c6d2c56",
    "assets/compare/540p-1-nnedi3.webp": "777ffd4da549daddddc9c202a22d232d6d5cba4bbd9a7e15ef142d722cfdd1f0",
    "assets/compare/540p-1-quality.webp": "44f76071a81faa74f5c724588cfb888ed965c1db4a069354b7a01af6813fbb29",
    "assets/compare/540p-2-ani4k.webp": "26c519f8bfc1ad03cc20f6670dcbb692dff2d24bf9c6f2d22ccd55a5ba5a6e28",
    "assets/compare/540p-2-anime4k_ul.webp": "a4644bec21bd17e7709b9895c4c8b67393bcd69cdc8d4d0df15b5930f3923afb",
    "assets/compare/540p-2-anisd.webp": "c9050113e66a71da254cf677cb22ef65e00f2229db4243c9539a40009d02d508",
    "assets/compare/540p-2-artcnn.webp": "9d05150ff56035907cb07e09e46c51a485ffa8cba1785ad8aa2f73c09bf0171a",
    "assets/compare/540p-2-bilinear.webp": "5d8d84861b8705cb978cff555cf263bada79f4d0fca084ab6bbf0788019e07c4",
    "assets/compare/540p-2-ewa_lanczossharp.webp": "05035b165cfce5e2e66b34250b495e48cb5e085847bb7b9d206da7d61b219814",
    "assets/compare/540p-2-fast.webp": "88827e4449385d17853bd95e959d057bc9f6dcc9392ba28f3f79fe0cdd13b9e4",
    "assets/compare/540p-2-locator.webp": "4dd362471cb9913c6727394db3685deeba101dc4dec36cf0a8fffcf1d5e75d43",
    "assets/compare/540p-2-nnedi3.webp": "d1399c397f5339aaf2ef746b9f30068f35773eb532532ce7724e3a3b209d7948",
    "assets/compare/540p-2-quality.webp": "e92e556a71a51f9daaecc35b46a07079a862c2466a33b2200f285be26f019722",
    "assets/compare/540p-3-ani4k.webp": "91bee745b5aefdc6822009ced304cc25dd1bdced6a86edcbb03cc657b42b408c",
    "assets/compare/540p-3-anime4k_ul.webp": "dc9b22ba18eed13c8e8f2b8be0e674c1c95fbe421457ccf7bef365220a770768",
    "assets/compare/540p-3-anisd.webp": "cb9384f455e69d3ae845b55885e48f27fa2ef89c820525766f273d2efab591d9",
    "assets/compare/540p-3-artcnn.webp": "f6bb7da53b1dae81f3689bcba647bd850c18dd65fb9d885a4a09a17ef413cc5e",
    "assets/compare/540p-3-bilinear.webp": "eb3af948dcc6d3f5a4e608ba0c67697c29edee692c49da749c4ea612be3ae7ed",
    "assets/compare/540p-3-ewa_lanczossharp.webp": "c1d24657efb9705b21bb4ecd18f8334183708fcd6240531bcec2c90e8652c96a",
    "assets/compare/540p-3-fast.webp": "372672aa4ec0e46ef40ec90fc8b770d662fa604381c0d29d8cf5be4c1bd1494f",
    "assets/compare/540p-3-locator.webp": "a46302de47881609da5270d5c0913c39d3523b9010e2202e0e78387f7537f128",
    "assets/compare/540p-3-nnedi3.webp": "7ae00b9e4eeeef4a91bd9f1be669c259784d347be78075553ef418eedf1bef9d",
    "assets/compare/540p-3-quality.webp": "d6bf970c3dd476c557edd8ae61bef1c75ae4ede4e35bad6b77ff210c4f3c4067",
    "assets/compare/540p-4-ani4k.webp": "4b9d57dcafce26a3944bc74de40810fecfc031ea71d7667bc3ca8fee56c58af9",
    "assets/compare/540p-4-anime4k_ul.webp": "1895e78abb52ca5d465807516ccd97ca0064c1aacc27a0bc8c8ba3b5dafca5b0",
    "assets/compare/540p-4-anisd.webp": "630924b6a6e791b823a7bbfd86552aa011d6f73fdb3eb366a4e75b791040fe1a",
    "assets/compare/540p-4-artcnn.webp": "1b5da2cd56ba3cbf8a6db11566378a9e777dc3f16b51db48873111b37fa244cb",
    "assets/compare/540p-4-bilinear.webp": "4d98072d9eed4812834e6aba9b9fbf47b57450578afdc20264f179afb7fbda31",
    "assets/compare/540p-4-ewa_lanczossharp.webp": "b5d4ac799f35acd78613f80196dbc5aa9659ed9a3f1a2d39c432b45aab989316",
    "assets/compare/540p-4-fast.webp": "b626030348fbd54b5213d1f26dad986583d9bd6ea41002a2e6c18c07772c5156",
    "assets/compare/540p-4-locator.webp": "37c226088832154aebaf92c8068095cfba0bc7cb2810953fce903637c26a5803",
    "assets/compare/540p-4-nnedi3.webp": "2cb9171a05119f015beaf2b20f4fdcd0518fa123a90d94a6867745db1ea491b6",
    "assets/compare/540p-4-quality.webp": "09b5df1c91fd1dc31867c5611028fc2df083ad7338d6ee68db708d6cdab33429",
    "assets/compare/540p-5-ani4k.webp": "dcaf977a1662ccaa2e0304896b7e84105976cfd770a25d1e5c0d59be9205d19a",
    "assets/compare/540p-5-anime4k_ul.webp": "2e02f119a65d7ab5cd89d868abc9e98767961d94c02c881220d5e906a649dad3",
    "assets/compare/540p-5-anisd.webp": "2cdd239c4ad9dfa354798b87497a80a7d8264130e7268cd61edfaf0d9b6cca8f",
    "assets/compare/540p-5-artcnn.webp": "90a613258b4b702e311b4fcd8ac9bd25c5128b15ac0b04a5f91cec2bee9c3905",
    "assets/compare/540p-5-bilinear.webp": "8964833ee24d5136c636478a01b81651c9f8c05431ba4ede40c2ff58fb0baac8",
    "assets/compare/540p-5-ewa_lanczossharp.webp": "51fb7ee441fe2112773d9914a8a4d8917d3560e20ed341cf917f59f70335182c",
    "assets/compare/540p-5-fast.webp": "aa561e256e9e2296790f16e521402bb047c53a0e665ffddc30fbe85a2563d688",
    "assets/compare/540p-5-locator.webp": "c9d6e6de271e5817bba779ed2abc609fd02fac7c827589d0627ce3577813a0bd",
    "assets/compare/540p-5-nnedi3.webp": "eae221a65bc3c2bc59caf7d181aa682528b9367e927956e4452d907157df5259",
    "assets/compare/540p-5-quality.webp": "6cdba50da32978a27b1c2caccd648e7fc13b23966c4907c9e64dff2bf2e74941",
    "assets/compare/540p-6-ani4k.webp": "8fc47815cdcc081b1a20022cc7848a3769bfc8046f077aed2c7a5971ebf94847",
    "assets/compare/540p-6-anime4k_ul.webp": "782c5127ecfd6fa1071ece89f658dea46f116b75ff2e29218cfec71bbbd8f8e4",
    "assets/compare/540p-6-anisd.webp": "32f5b2ea4b3901da15fdc90e337b97843ac7449131c541bfca0c23d25c53c39a",
    "assets/compare/540p-6-artcnn.webp": "4f9742b54a1041e62b6b2020479253026c58395bc4a3f419e8bbcb7f18d6a05e",
    "assets/compare/540p-6-bilinear.webp": "a5e5c12690a5fd56d8c03e21ed005ee87f799a5bba7b7e89225b14a2bff6828b",
    "assets/compare/540p-6-ewa_lanczossharp.webp": "e6d6edc5cc932e2a865abcdaa07f102424871293f03d4452197d8c3c313edf4d",
    "assets/compare/540p-6-fast.webp": "d7b3feca3cb1f31d5ba85bb1b2724e1e842bdecb774eb8419e9885cfee6f36b2",
    "assets/compare/540p-6-locator.webp": "8afd604ec56c09449dceaed71c46ed9bb42100ef01a83076e4779590b45c3eed",
    "assets/compare/540p-6-nnedi3.webp": "77984ea5597629c8edf9aa6a67cccc8d6e25582e84207b17579ec48332969825",
    "assets/compare/540p-6-quality.webp": "ac66c6a6dee21cf5453997f0eb4bf30aeb6354b2ac7307b7628ab237841e5bd3",
    "assets/compare/540p-7-ani4k.webp": "6cd4097461665a70d7cbf04d8820893fc4a0809a4949f2b77d1adadbd261027f",
    "assets/compare/540p-7-anime4k_ul.webp": "540a1268c67778780b5469c19e3519e66035e8e300e4df30b7d58c73c3765f8e",
    "assets/compare/540p-7-anisd.webp": "22288985e1efd675e6e9fc77f996f37e65ad783ce4501a0d4a7f87f5a77495fb",
    "assets/compare/540p-7-artcnn.webp": "20ccc67fe8ed914da81761aaa61c7f4c2520598f46ed55ea98a9f3f0d89237a4",
    "assets/compare/540p-7-bilinear.webp": "fde12a14633d71c3317d95a99a38bb25a909e3a12973811413de88ef9d4da6d5",
    "assets/compare/540p-7-ewa_lanczossharp.webp": "ef9047766f2e4476873306b8f0fe1eb9d3fabb925e4387b32b64b59c3eea4d01",
    "assets/compare/540p-7-fast.webp": "22e858042ce249b681c22a19de10542e13584a2ddb8f9fd287ef0decfcdca39e",
    "assets/compare/540p-7-locator.webp": "2583319fe0fb8f39fe4d7dc4e314077d9b7757f92c49b8ec70335454e7114943",
    "assets/compare/540p-7-nnedi3.webp": "077bbaf3ae93c030ed0f07450ecd686e516571fc3671328dd4a44c2ed5082851",
    "assets/compare/540p-7-quality.webp": "cacc1bc795ff9ff0a5d39a02bd93191eff5c30ea3521b392867fbd208e6ad022",
    "assets/compare/540p-8-ani4k.webp": "3cbb4fafdd37fcd5b98ac26b23a7ec06aa90c2eea6e4291dee7b1394de65db22",
    "assets/compare/540p-8-anime4k_ul.webp": "1b62a6525baadc9fa9ce71d22aad01a0e85ee7281024deafa80cae910b244cc2",
    "assets/compare/540p-8-anisd.webp": "f2f7a00e07744b8c3fc880be045a30e522aa7e96e38fe479917339b4541d9aa9",
    "assets/compare/540p-8-artcnn.webp": "e8c590a1e8313cdc68975b3683763f06bc2a5a093d6f7327fec1868730ae4f51",
    "assets/compare/540p-8-bilinear.webp": "79b36a918d887a9ea5b28e10daefe0789646197d44f1ee0d3ff5e1c5b29d7bcb",
    "assets/compare/540p-8-ewa_lanczossharp.webp": "b022eabe03799ef05008fe3c5dacfd6d45dc8675b05b2ec95557678882a0b9aa",
    "assets/compare/540p-8-fast.webp": "3f1128822fe1e939d2d9c4cad57741707e305b41251cf8026979542020174c08",
    "assets/compare/540p-8-locator.webp": "c2a49c2ae01df327bdea94e89cb4834a52a12c2040efb821eeb4e8c642df3b09",
    "assets/compare/540p-8-nnedi3.webp": "ad856550cd199bfd484e5d413da7b71f825f479891b519121cb886a0b90671d3",
    "assets/compare/540p-8-quality.webp": "828e32c925b06dd78bbf2cfa3c80b8bf3ba9e68bf475ab025bad6bb03e6f15af",
    "assets/compare/720p-0-ani4k.webp": "c89d24b4e943d466ff2c61a7590761b0efaf892ca539f942ff083674d362a114",
    "assets/compare/720p-0-anime4k_ul.webp": "2841070ca12053f96c35f6ca1d872d900546aaf2315ca0216fc94a7707bc93ff",
    "assets/compare/720p-0-anisd.webp": "4f6602e0ee525a4260662e85bb4bc4db263f9610523d60dbb1a51a14d0adb4bb",
    "assets/compare/720p-0-artcnn.webp": "e895541300b4d99f355d36f8f914c6a53c0214023251a0cad1658ad7400e083f",
    "assets/compare/720p-0-bilinear.webp": "da9b862f5fa876dada3f59e83c5a7ac9a88442b98a94946e23b03c60936f785c",
    "assets/compare/720p-0-ewa_lanczossharp.webp": "bc1402ea808676795d7af626e9ce7588e1d645b1f5eaeaf998688d0dc5b5bc89",
    "assets/compare/720p-0-fast.webp": "66bd0fc4fa66f68db22dec36ae975d7662f775607e0089346ccc81f8cab2872e",
    "assets/compare/720p-0-locator.webp": "488ea1211112bb28a57425602899058d8dd3485204f5b6af830869bedf37fd4c",
    "assets/compare/720p-0-nnedi3.webp": "b7347e638a8758028c06c2c3c3e82e5a458ba05bf807dfbf33c6f2ac78eb4c39",
    "assets/compare/720p-0-quality.webp": "7e52f1b4954a7d30818478914a9c20d36c4d138a255ee85846224fc9d93d7f60",
    "assets/compare/720p-1-ani4k.webp": "3b7e985285330a2036f9099b269eec54e67b17dc7d649820d355e68bc5c430b1",
    "assets/compare/720p-1-anime4k_ul.webp": "30f5692bc5853c898bd3ef1f6f39a3b7e69fcefdea7cf6f6a066ebc2b2270ca2",
    "assets/compare/720p-1-anisd.webp": "163f00fac2e65b1abcc2ce122075c8981f5347a019b05c958e40266835de9105",
    "assets/compare/720p-1-artcnn.webp": "98cb49962666763f38f946e689b9dff6de15e3afc30476d7378263225a15c787",
    "assets/compare/720p-1-bilinear.webp": "df17b6bdfb800841bb55cdac93d118b6e7578ecf53dd81f03bba776702381de2",
    "assets/compare/720p-1-ewa_lanczossharp.webp": "2ea5774c1c7b05e3d234e97dbf672bf4c9a7bb1f2c6ffb1a0a54c6d100b77e9b",
    "assets/compare/720p-1-fast.webp": "565bca31f53c0889ce0ae8902f3b52f39733303d5f44a6f6814419d05cfe2c10",
    "assets/compare/720p-1-locator.webp": "4a24ea49ddecd4d57c9a5eb8733a538b6e16cf1dea162c2ea2d324d86b3ae622",
    "assets/compare/720p-1-nnedi3.webp": "b28690d599707d407be2d78128f42c69a9b260e99e681dc06ca54acdf39b2fd8",
    "assets/compare/720p-1-quality.webp": "e68e132074d5eed0ad1cea446e0dce8c44a5e9ef819581890618d43632e96a6f",
    "assets/compare/720p-2-ani4k.webp": "b0f69692d050f3e41219eb3021bc978f3a9f76766386c8ec2c262ac54e062ef8",
    "assets/compare/720p-2-anime4k_ul.webp": "2587be419ab6d94e70c6a6b7f91e24ea5291eeacb729d062e51e7e753953d9d3",
    "assets/compare/720p-2-anisd.webp": "2f1358cbf188a7f3e4c776c671e21c71baf9256c240dfe74eeeef1f53972cb5a",
    "assets/compare/720p-2-artcnn.webp": "16899f5da7e45b07c6af014549c445ffe20f7537adc8c0aa296650a7bb6195b9",
    "assets/compare/720p-2-bilinear.webp": "8cc6dcd64c140b91513603eedff0c15e8000a3a293fc8fc6622d6eaaadcba208",
    "assets/compare/720p-2-ewa_lanczossharp.webp": "3eafc9b1575ec4958bbb44c85af124b30a96ef62f0c2f6d0ba7fa2c13ba64a9d",
    "assets/compare/720p-2-fast.webp": "9d92867c67a6ba60e03a15341a7caa04b43ea4ae6a7c821cd5124e615bd8e679",
    "assets/compare/720p-2-locator.webp": "3af5aa332f1f939cb6e670b172212efc755073db798c20080befc49662243279",
    "assets/compare/720p-2-nnedi3.webp": "162d8f61f6b61c6d320cb453d3f711cc12dc9a00566a1bf63713b3bb92116e15",
    "assets/compare/720p-2-quality.webp": "6cb46668399a654098fce7f0b78ebc9b71e934f55247a073cf04d7319664fe24",
    "assets/compare/720p-3-ani4k.webp": "41ff52b6ec00ef357572f25b714d76833ab37d86d8b7371e89d5a0b6f9b57744",
    "assets/compare/720p-3-anime4k_ul.webp": "f93ebdc59129fb610f0b031b88db61ac524e3741c9dec0f51953cb19e935eee7",
    "assets/compare/720p-3-anisd.webp": "8c1c954dee5f5dfaa6e589b8f85a634f474859fab6bc8a177c936493e07a9c76",
    "assets/compare/720p-3-artcnn.webp": "1d10dca08338327342718d0b2ba49be95af77f1d3fbc0dfed7925f0836c49dee",
    "assets/compare/720p-3-bilinear.webp": "742d5206cab0442b79b11e3ab48e6e10584b0b0c61451ae8cad231ea08117aff",
    "assets/compare/720p-3-ewa_lanczossharp.webp": "03c5a78d1d8b149828f4c6f517b56a58f07cfcd4b766c18dd13e84380dfcd08b",
    "assets/compare/720p-3-fast.webp": "35ec7b779ea48458e701ea281c357f246e817a3a8d53966a7d639e99aaffb417",
    "assets/compare/720p-3-locator.webp": "8567120e79729b3fdab95db8590a7062f70667197a0057130934e22fde20fb1f",
    "assets/compare/720p-3-nnedi3.webp": "4c4f019482edf326b23c4b074c13aa5f4103b31a23d51d923561ee6a382d6620",
    "assets/compare/720p-3-quality.webp": "e15250bd102b4fee52010e2d73bbaf7dc5a5fbc24126707504c917469aedd768",
    "assets/compare/720p-4-ani4k.webp": "636995cedbfa1ab7bfdb784152c31c7e50d4f71d94f9c8d73f52b9fd1e0ab5ae",
    "assets/compare/720p-4-anime4k_ul.webp": "34bfad12756712f8c9e93722fba48215f28d7b69d6e216c0612ba2323f328d82",
    "assets/compare/720p-4-anisd.webp": "56beca3e7fe97757afe80d77466fba653ad452545f48bbd567639e7ad2b5d412",
    "assets/compare/720p-4-artcnn.webp": "377f8531c4aa64962caa066ba46d3fc6af3355682b4b4b8a6beffdd45d51a469",
    "assets/compare/720p-4-bilinear.webp": "b9c91a65b25d4054d15f434a5cc4a0646d5717ea65c30ca89b50d38854158058",
    "assets/compare/720p-4-ewa_lanczossharp.webp": "944a6f6fc924cc28e8e609a8bd3e3bfed897325dbc786e7955057c5b83a36ca3",
    "assets/compare/720p-4-fast.webp": "35fef8719e37f171001a336da537759d56d3562ba93ebb9b5e6d8984584d16e2",
    "assets/compare/720p-4-locator.webp": "aa12f9aa55718f9a0af58e49c605b0423d680eeebca208193874c166ef961c81",
    "assets/compare/720p-4-nnedi3.webp": "a84cf571280b88e068bbef8bb6dee25c0c07c84b34280f2e52b584ef4a60e91a",
    "assets/compare/720p-4-quality.webp": "bcaf2e8afe8a46a1e5c7d326377acb30513480bd760dbb8b77afe9cf76ac1f12",
    "assets/compare/720p-5-ani4k.webp": "7102ba9d26a1317beffcde44a1c0a80eba97e506102142f536fd770e186a2735",
    "assets/compare/720p-5-anime4k_ul.webp": "0905dca35d7663a1e233454d566803abe95204ed8219642ad10e79c98a9654d7",
    "assets/compare/720p-5-anisd.webp": "ee48b48c68b4309d6ccd4238c6e2a99aa686ea2788edf199a62f07d6ed36b2c3",
    "assets/compare/720p-5-artcnn.webp": "3ee09f97908d44e99aed49dd5b906152e515911af51d9e50ad2bce3c84e655ee",
    "assets/compare/720p-5-bilinear.webp": "ba709434912634d9166efcefdcc8722b056cd68d01013f9c10e95940a56502f1",
    "assets/compare/720p-5-ewa_lanczossharp.webp": "2ae61658ca5706b2838fe33e95e806be2b19e3f2448d8bcb2b195b11e0a65d25",
    "assets/compare/720p-5-fast.webp": "2ceb275d1f573e0a7d08873c8ef46302d6fe59013af9cdff4cf2f649bf196db4",
    "assets/compare/720p-5-locator.webp": "5778d643fa024a49b189dea1fc2a1fa586aaca9ae1929cb0aa8f23d7042e2c23",
    "assets/compare/720p-5-nnedi3.webp": "8eacc33991b248997483efd74f6a1c28ad9ff17f6c7dda48e0b13d0334667775",
    "assets/compare/720p-5-quality.webp": "6e7348402a0fcc7c6ec3cec9d01d655f2fe54fe54ff07c2a0e993431ce5c54c0",
    "assets/compare/720p-6-ani4k.webp": "fc42c92107c289cb4de06dcb4e73ab640aea887436d9f56f00da934abec0065f",
    "assets/compare/720p-6-anime4k_ul.webp": "78660d42855ed680c82daaf4dd98264b39280e0c2456bc6337b122385bf44844",
    "assets/compare/720p-6-anisd.webp": "92f5f5d22913c460a9d5909b6dcef41070af8b105570b06e16ed037fcf370424",
    "assets/compare/720p-6-artcnn.webp": "d893a3953429d2a72b95785361210e2b95dc76e69b0b6b4afa7154f44791f2fc",
    "assets/compare/720p-6-bilinear.webp": "98ae57d5565b5a8a14c3aea0a0b9e8cd7bf6e4ec9ac356245767105cbb7fd19b",
    "assets/compare/720p-6-ewa_lanczossharp.webp": "5e7db586ff03c2c11477c5d373b57ded27fe92882c862a12f61b0488466f037f",
    "assets/compare/720p-6-fast.webp": "9bae16d4e00f0a58417ac46951800fb15867e85c2473941979d21a46af6652e8",
    "assets/compare/720p-6-locator.webp": "d31e31f55ce1f1ae601665cad4e4680606b007bbc0cfa021606cd44f3f841539",
    "assets/compare/720p-6-nnedi3.webp": "f51659f44a6c90d93995723a0dc08a0eb482934d08cf20757bf2faeadb215223",
    "assets/compare/720p-6-quality.webp": "1ccf1b7e47279fec72d1e1f1a0843ef9ba546c47c82d5b3ef9ca1654105bc719",
    "assets/compare/720p-7-ani4k.webp": "97b18eab3ef3df14c420f86ed7a6b81bdef2438489a148ed04909c23f45fa309",
    "assets/compare/720p-7-anime4k_ul.webp": "6da69e16dc1101ec7fe2b8cd106fa4ec4d420fcdb3718218022196cb8d2ec6d2",
    "assets/compare/720p-7-anisd.webp": "6fd650485d6a874c41782f729ce9756215ec3edf3bf327f9837ff4579a56f35e",
    "assets/compare/720p-7-artcnn.webp": "ff378d219bf3589491b95010190b7f75292991f4ef8a0ebee09d6c677b0ea572",
    "assets/compare/720p-7-bilinear.webp": "7220e8c77188f7caed723e2de5ad74edde1b85c4817622c05144612ca92ac621",
    "assets/compare/720p-7-ewa_lanczossharp.webp": "260012e4ff5aad5e93631cd890b3fd2f6a5e24a920f4c365f804b2c5403de50e",
    "assets/compare/720p-7-fast.webp": "27db20dc2d706bfccb9643ce04c3564d848009076c3d967192d2c31cf8bcfa0c",
    "assets/compare/720p-7-locator.webp": "452eda9cd6ed9c18067107b71d32af1453859224f3101f4eee78d0187af089e6",
    "assets/compare/720p-7-nnedi3.webp": "9144404e2fecfe7bf87db3c5cd5077e36518239963e225c6277da8e4ce44127c",
    "assets/compare/720p-7-quality.webp": "7c393f998a85f979f8deb7198897ecfddaac2f83fb53a12b3e5ef1f39026a58b",
    "assets/compare/720p-8-ani4k.webp": "7ac5bd4e776f0690288e98c1abf843da82e2997fd156f1aef8ee257f35cd6bcd",
    "assets/compare/720p-8-anime4k_ul.webp": "dedc8e244faabfefc7e057a7abe187eae6e2f77cabcec9cabd2e1bd2fae254d1",
    "assets/compare/720p-8-anisd.webp": "42273e434ff43e5580ae7433960402bbdee1f57f38895659b285291578dbf6cc",
    "assets/compare/720p-8-artcnn.webp": "1b9c6c780148a2a2073f117140de7d9548e028b8e76cb4409599548cb3cc0801",
    "assets/compare/720p-8-bilinear.webp": "3644190db0565c525e7829991adf806a652ee530a311c82d87b091133d8a4233",
    "assets/compare/720p-8-ewa_lanczossharp.webp": "6d86eba0d6a31c00d247d2cc7e0f5d88c03de6f446c0676d68d246dd338ecdc2",
    "assets/compare/720p-8-fast.webp": "3eb2b9fde9c10be1e130585bf5e5f15fcafbb5f172aecf77e8c77595cc17209d",
    "assets/compare/720p-8-locator.webp": "53052e43554762df75e8384420d3b0e82fd843c46ee9e41a5df88dcef820672a",
    "assets/compare/720p-8-nnedi3.webp": "ebba3e9e19501bf17b37acd25329430098d7783d184b092ad5ab942bacb2e204",
    "assets/compare/720p-8-quality.webp": "58a36492c3affe5ecce05e2a92856ea9282cb952e3bbfa2954754c38982a6054",
    "assets/compare/0-ani4k.webp": "56ba1c0c9ac400465974ea27d7a8941b553f54252dfdbdbd5591501e8e5c1d9e",
    "assets/compare/0-anime4k_ul.webp": "096cee0b668fee6fc54db72600edd8a36c90754bf5d073414faac499a7b6a4cb",
    "assets/compare/0-anisd.webp": "30a05f235f050c4802a5699e36b89bd50fe508b4af22b9852dbb7a77d49b5cfe",
    "assets/compare/0-artcnn.webp": "aa091adcd0e389772fb3e671ea68cc2e148ac11586e59fd2a52baf2f3934d5b1",
    "assets/compare/0-bilinear.webp": "db02c10c2f0c01ef1069066c302f265eadd42af60366bd11495ca7e24bce4984",
    "assets/compare/0-ewa_lanczossharp.webp": "96a7b32c089ee83bece599a2d67d7754b2f6d481e7d65e22e63ccea316469ce8",
    "assets/compare/0-fast.webp": "fd54ca87d04483a8d34c3aaacd5bc5dcc1e10d19b1e4c81b0d03b8bc06330056",
    "assets/compare/0-locator.webp": "1ec2b854caed2ad36590243cbacc037bdae927251858f7cf453af7d2ced41346",
    "assets/compare/0-nnedi3.webp": "2a447beb04326436bf137fadf9b3cb385ba8529fab530f4252a17d636ec9a915",
    "assets/compare/0-quality.webp": "a537fb7a3936fea42ffbc886e3db5867a9f2469455f8afb796cf6ce10a64a082",
    "assets/compare/1-ani4k.webp": "8e771507a172210b0dd232fdc6760006168fca47a30c06e8845c5d83542da922",
    "assets/compare/1-anime4k_ul.webp": "de74bfe8698210872a517f2e4c946be4e947aeae0609a70b27301e7d519dec9c",
    "assets/compare/1-anisd.webp": "68362564a637482a79dc6817c9036844c9ace219051aff0af2e95635bb0f8f38",
    "assets/compare/1-artcnn.webp": "c90c50bcc1503ccbfee54519a74bbb497c1551e181b1c71f7563396794b8f215",
    "assets/compare/1-bilinear.webp": "406cc284e08396c877435b072db1487f73535d445bffb1d9c4d311beb6fcfc3b",
    "assets/compare/1-ewa_lanczossharp.webp": "ab3dae6ebcfaa148b108681a21bb851ab1b6b952c644f1029f2e0fd1865db4ae",
    "assets/compare/1-fast.webp": "da722629550156841ecef1db1b7be6303332f57d85b1e8190230c70d5eb35951",
    "assets/compare/1-locator.webp": "a39d88870481b4d575660afdf45241179467e3187ca692d25a4508b564fce6a9",
    "assets/compare/1-nnedi3.webp": "c888ee5970775abb870019828ba24216396b4b7821a87531a99a5a21dd7b1863",
    "assets/compare/1-quality.webp": "a2fc6b492ae0eeae3b9882b84316b416a5f2f4e3776860aeaa19fdd903492b08",
    "assets/compare/2-ani4k.webp": "9b66a5b4b124614597d7c5142703f1046b0ce92528f3adb77562d38c1df5af5a",
    "assets/compare/2-anime4k_ul.webp": "cf480ddd829da930e00cfebacdadf33316d002fffe219b38c39284846b8d115a",
    "assets/compare/2-anisd.webp": "b4795d5a2faae1deefc9705738c9b321528537efbba47e355940b8d572c0cc24",
    "assets/compare/2-artcnn.webp": "25a77b4475a5f01f58299c74028a1520a2f9ee17ab4dc1d849611825077f918f",
    "assets/compare/2-bilinear.webp": "aecb42da90bac1becb5ee689cc21dc4dda96fc2f834b4b7885f269fc01d12729",
    "assets/compare/2-ewa_lanczossharp.webp": "b2fbb56f47162e49a22f6dec3de535323ef9e6c0f8dea1c68dad896fec9c0158",
    "assets/compare/2-fast.webp": "0a9c830cde1f87c84f0bf223ded2ede6643c819ee853801622502400b1d6e0c2",
    "assets/compare/2-locator.webp": "8f645e0c641d929c910e0cfcdbb806fe66b79528b7a30cf32911d841d0966618",
    "assets/compare/2-nnedi3.webp": "465207c19f90dace9578beb3d1be69a329f10cc8c31b7612934d4c1fea3a329f",
    "assets/compare/2-quality.webp": "7e440a17c9be5338d6bbd8e0b737d4b6c35cc64fb143e7692a11c3423e2ff5ff",
    "assets/compare/3-ani4k.webp": "593b89ae67db28e50012b74aef3bf61dbf539e3afd4f7bcc1bf286e44d76f204",
    "assets/compare/3-anime4k_ul.webp": "27b4a5f5f3af4750130facd08f34673a6f76a8981462abb3a3cae5b55281c30d",
    "assets/compare/3-anisd.webp": "5418f44c720e0d84591af2781d8da84cc36e0026f0d9d91cade8e36509b35c59",
    "assets/compare/3-artcnn.webp": "af8d7af5624aac9b391c8d070526f970f27847ea61d7c10943f4105c87d99f1c",
    "assets/compare/3-bilinear.webp": "ce5b198cbd3e72aff41c111bda9221bf0572e6606fc5e98d19e65b907cdef4c2",
    "assets/compare/3-ewa_lanczossharp.webp": "7fea8a539ab11c322dd6633e43fa82539f7f73ae0d5151b895b223f7476e8d92",
    "assets/compare/3-fast.webp": "4cfdb33101e0d2591f6727c6ad4ab1be9b5a81827ce7b20a2891c50234d073f6",
    "assets/compare/3-locator.webp": "ef77fdc499ffbaad42557634aa8c0d8c6f724795610f13a1782314689b60bf2d",
    "assets/compare/3-nnedi3.webp": "c8c93659da7fc801c2c49a72701245fcecc86b08a8b3c40d9a9d3a59bd0f516d",
    "assets/compare/3-quality.webp": "aafb770fbaa3bb65751ec47daf0b2c71383f37e7aeb5d9d4ce7279cbbd6f9896",
    "assets/compare/4-ani4k.webp": "b7b06b14263afc60a37b3727554d159aa53df37a3963814fbba276ea320a2ec0",
    "assets/compare/4-anime4k_ul.webp": "7f7fed2cc1d83fcaf82ea580019cf0228f70c21bb36ebe4350a187219a81fe1c",
    "assets/compare/4-anisd.webp": "19a9e5fc462590556c61301afeadb5dea6ccb7f688ac0d5748718cc2637182ec",
    "assets/compare/4-artcnn.webp": "a451326666ac0c0cc572f4be0355cf69b7174f150a5e7084aeb3edc6e1b74ee1",
    "assets/compare/4-bilinear.webp": "208f374aa1372be4c1d6afd61f66edfd33c290adaa21f318293882f9feace86e",
    "assets/compare/4-ewa_lanczossharp.webp": "2a03239fed9ac0192b4ac987c53cb59867ddf5a17e36f70feb643801e34e6608",
    "assets/compare/4-fast.webp": "f5d7d874d654b7d2f3acc412db0250d9e78ad74bf8c7a1d1ba5c04242085014a",
    "assets/compare/4-locator.webp": "7c08af5ded1b773399b5e6d35e4c339db8c64077d8094f067ef567d7230be294",
    "assets/compare/4-nnedi3.webp": "8d6a9e165d44afcdb334791e48d171db9ebfc8130e28f3d6d5527c9c8210e55b",
    "assets/compare/4-quality.webp": "0f6909a2f0e34845c4f90cc3d8709c49c8f2b34c87a001b2945c2845a501fd23",
    "assets/compare/5-ani4k.webp": "9348c57b288491f939dfc85a6d51e136ca1f5c2e59a657b5cbfe1874e58376b4",
    "assets/compare/5-anime4k_ul.webp": "a9f3cc9a4a521e8980a9ff5cf56d7cc3569e34d037da418172f66adbd9c4b0ff",
    "assets/compare/5-anisd.webp": "86911cc1b8fd542cfd570b600c64430d5c16eb2e7fba4a9cf790ca7d3c612a85",
    "assets/compare/5-artcnn.webp": "0ed204b427b938168c479b2959138160114e439bc8aa1f3d1376a8d94de8ee73",
    "assets/compare/5-bilinear.webp": "d4603b82f3b9d6472129458acb880a89e92d5aac0bdeebe5c9643084980b8ea0",
    "assets/compare/5-ewa_lanczossharp.webp": "dd870293a76df8f4f64ac9c8bdf59f71fb98fdac2dd2404bfe5d7f27df1a56ef",
    "assets/compare/5-fast.webp": "15cada3c56e6bb67916e34a14542282939f0111e32650b3cfc975c33d09cdf08",
    "assets/compare/5-locator.webp": "c1d12c88ac5ba4880b3f030f1b801003ad43474cf18355b3b3f892076f2da8e3",
    "assets/compare/5-nnedi3.webp": "96ce56f7755823cb92fa559e7edc5e2a7f971313c9e27b60a4e83c7117b9b43e",
    "assets/compare/5-quality.webp": "dc4c883174ada96274e2a3a2481eefc335a42d85a7e3c39fff1f9b2f3d801abb",
    "assets/compare/6-ani4k.webp": "c80f8ced3d27a44d90592e07ff846f692a94a93f1bd4205c2861bdaf3813e363",
    "assets/compare/6-anime4k_ul.webp": "600d3bcbdd895ae2dc15506507b36ca19da0e6142a2c6b9f9eca2d6851412f91",
    "assets/compare/6-anisd.webp": "eb1a5d865d810d9e5d84e586e635ae8429980009302af5d750cddc069f2b2844",
    "assets/compare/6-artcnn.webp": "d2425d9b4073ef94f36c9f5e8778e798143d264b34b4098bce30776e85f9fea4",
    "assets/compare/6-bilinear.webp": "c42472fb949db49f4e69da75194c5fd5734c774957b2a61aa82cd04308dcbf69",
    "assets/compare/6-ewa_lanczossharp.webp": "f7eff3a47118f154facbf7a50c854e12297149fccf073ac396f583975e5cb4d0",
    "assets/compare/6-fast.webp": "5b96d1caf2b145a3073f8812f27d049b3c065d2f0184dc4b4016f77eb1bc90ac",
    "assets/compare/6-locator.webp": "45d753cbb8537a6097642cdd1149ce1c5f103bb3aa3830ea0ae68f0ca25203da",
    "assets/compare/6-nnedi3.webp": "58272fc9b1ce82eeab3086ba68eb464e5462582af911348b50383f17b9fa7fde",
    "assets/compare/6-quality.webp": "d0756f0a9c320c97b0cef8e23d527d695123a8e15f464c30c0eaa711299d91a5",
    "assets/compare/7-ani4k.webp": "6e7e4a221bbd290b4dee3df8c4f5b46f0712535b5ea7515ffc0121dd64d09985",
    "assets/compare/7-anime4k_ul.webp": "464f63be073dffe9431a9154a4d89cf745ddae7ab9a86ca0d87e531671d466c1",
    "assets/compare/7-anisd.webp": "ad589dde179d1f76c2c63101f6d854e718313e276e89c8d50e2c14260eed01d3",
    "assets/compare/7-artcnn.webp": "c9a3418b90b99436a4607fa1fdace808d8f48ac4fe1029149b67f7255e423bf9",
    "assets/compare/7-bilinear.webp": "ef8d9edcc499e1126e17dca4865044bd2507a360aa6eaf35a283ac59c3d2c5d7",
    "assets/compare/7-ewa_lanczossharp.webp": "22596119bce14390025c9b1b7a2362043fc5930eee4c6e31e4314b677666fe21",
    "assets/compare/7-fast.webp": "332b43d72588c0863401bb1e7c01588a029ed65764fefb99bcc06ce566eead15",
    "assets/compare/7-locator.webp": "4974ecf1a3459e50443751e24f7e9331fb3587f3ae62aef050241d7489f166c5",
    "assets/compare/7-nnedi3.webp": "51d8378c34a80c8e459c6b6603f7bc9eabd07796c7908da12272751d9c8ddb91",
    "assets/compare/7-quality.webp": "df77b2b27def349676dcfa02fef23a2173d06aeae863d4ca0de87cace7916721",
    "assets/compare/8-ani4k.webp": "bb48a8b7f4bf40d432f09a946da2fa2425846487972522aec1361fcdca44b19f",
    "assets/compare/8-anime4k_ul.webp": "ab771747daeb3413dd3af1c772982be16b28f1cf6b1cff8975849008daa60c14",
    "assets/compare/8-anisd.webp": "67cf814ff6abd19215738362aa6ebb7c07d08051fc5a7ac9e55c337d5d70196b",
    "assets/compare/8-artcnn.webp": "bf02c042f1481610f49f483c0340e1b068619200214959fcb45a4f7fd3ddb920",
    "assets/compare/8-bilinear.webp": "b236d62bf6e0b215be9fc0f17b0daa242b71500480a453ee3ff3c8bc54970924",
    "assets/compare/8-ewa_lanczossharp.webp": "5f1dd75210848e1b14383927a7e824cd9d2768ce6166ebb39154085949b571af",
    "assets/compare/8-fast.webp": "bcd6c57b6284f5c1d195b8e6cf990ba398418990439da7c4d0075f0dead3d458",
    "assets/compare/8-locator.webp": "748a41c55e090f3eb3dd1ed24332174ef7ecb74d2bb23d61d313f36f378c6924",
    "assets/compare/8-nnedi3.webp": "eb6aef93476e77f70f392b133ed5b8bf450616534c06ad8b8ab1c7326b87fba8",
    "assets/compare/8-quality.webp": "d0f03090cc493284ca429500e07c15728fa272446526ee521cb71cf907bb2636",
    "assets/lpips.png": "91e9bf2fbfdaceacb5ba51aae492e2b0e115b13026e2b9e69ef2f704d2541778",
    "assets/lpips.zh-TW.png": "3a101ad33b69a64419f208329576772dcc3e528af3fe56e5d1dc27e2a5fbe27b",
    "assets/psnr.png": "3374c0d64b6dd52bb39a038e65bb9ba7af15ea1db3597f3cf7446edb2c77483b",
    "assets/psnr.zh-TW.png": "6aff338a56fe9f7ab6e3c8a4fd7b98d4faec573d97fa0ec7070c6beb8bdd3387",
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
    # Only the pinned temporal shader and reviewed crops may exceed 1 MiB.
    if name == "GLSL/AniMender-Quality-x2.glsl" and size > MAX_SIZE:
        data = path.read_bytes() if oid is None else git("cat-file", "blob", oid)
        if hashlib.sha256(data).hexdigest() != "23b667ccdc833ad949aa7d1d63f9abd3c6da3edf73811475181942aa0c820451":
            return "unverified Quality shader"
    elif size > MAX_SIZE and (name not in DEMO_SHA256 or size > 1_074_830):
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
