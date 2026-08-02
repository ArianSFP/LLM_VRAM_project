"""Authenticated, fail-closed replay of the observed Qwen layer-38/39 suffix.

The entry point in this module is deliberately narrower than a generic model
runner.  It accepts only a raw capture authenticated by
``raw_capture_assembler``, the pinned GGUF, and ordinal identities from the
frozen smoke graph.  Every reset point is therefore explicit.  Controlled
fixtures can exercise the mathematical helpers, but the result writer accepts
only a completed genuine replay.

The continuous dequantized-Q8/float64 path is compared with captured llama.cpp
float32 boundaries.  Those comparisons are empirical replay diagnostics, not
universal floating-point error bounds and not token certificates.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import shutil
import sys
import tempfile
from types import MappingProxyType
from typing import Any, Final, Iterable, Mapping, Protocol, Sequence

import numpy as np

# ``raw_capture_assembler`` deliberately remains executable as a standalone
# WORK_DIR module and imports its schema peer by basename.  Make that sibling
# visible while retaining package-relative imports for the mathematical code.
_SRC_DIRECTORY = str(Path(__file__).resolve().parent)
if _SRC_DIRECTORY not in sys.path:
    sys.path.insert(0, _SRC_DIRECTORY)

try:  # Package imports in the repository checkout.
    from .gguf_tensor_reader import (
        EXPECTED_MODEL_BYTES,
        EXPECTED_MODEL_SHA256,
        GGUFIndex,
        GGUFReadError,
        ReadOnlyGGUFTensorReader,
        QwenGeometryExpectations,
        read_gguf_index,
        validate_qwen35moe_geometry,
    )
    from .k2_trace_adapter import GraphTensorIdentity
    from .raw_capture_assembler import (
        AssembledRawCapture,
        EXPECTED_LLAMA_CPP_COMMIT,
        RawCaptureAssemblyError,
        assemble_raw_capture,
    )
    from .swiglu_remainder import silu_value
    from .two_layer_replay import (
        ArithmeticContract,
        AuthenticatedAttentionContext,
        AuthenticatedAttentionMask,
        AuthenticatedRoPEInputs,
        BOUNDARY_COMPARISON_SCHEMA,
        BoundaryComparison,
        CONTROLLED_OPERATION_TELEMETRY_SCHEMA,
        SCALE_AWARE_TELEMETRY_SCHEMA,
        compare_captured_boundary,
        controlled_float32_float64_operation_metrics,
        depthwise_causal_conv1d_float64,
        full_attention_post_update_kv_float64,
        gated_delta_net_float64,
        gated_delta_postprocess_float64,
        gdn_captured_state_to_logical_float64,
        gdn_logical_state_to_captured_float64,
        prepare_gated_delta_inputs_float64,
        replay_array_content_sha256,
        residual_add_float64,
        rmsnorm_float64,
        sigmoid_float64,
        softmax_float64,
    )
except ImportError:  # Standalone WORK_DIR mirrored to RunPod.
    from gguf_tensor_reader import (  # type: ignore
        EXPECTED_MODEL_BYTES,
        EXPECTED_MODEL_SHA256,
        GGUFIndex,
        GGUFReadError,
        ReadOnlyGGUFTensorReader,
        QwenGeometryExpectations,
        read_gguf_index,
        validate_qwen35moe_geometry,
    )
    from k2_trace_adapter import GraphTensorIdentity  # type: ignore
    from raw_capture_assembler import (  # type: ignore
        AssembledRawCapture,
        EXPECTED_LLAMA_CPP_COMMIT,
        RawCaptureAssemblyError,
        assemble_raw_capture,
    )
    from swiglu_remainder import silu_value  # type: ignore
    from two_layer_replay import (  # type: ignore
        ArithmeticContract,
        AuthenticatedAttentionContext,
        AuthenticatedAttentionMask,
        AuthenticatedRoPEInputs,
        BOUNDARY_COMPARISON_SCHEMA,
        BoundaryComparison,
        CONTROLLED_OPERATION_TELEMETRY_SCHEMA,
        SCALE_AWARE_TELEMETRY_SCHEMA,
        compare_captured_boundary,
        controlled_float32_float64_operation_metrics,
        depthwise_causal_conv1d_float64,
        full_attention_post_update_kv_float64,
        gated_delta_net_float64,
        gated_delta_postprocess_float64,
        gdn_captured_state_to_logical_float64,
        gdn_logical_state_to_captured_float64,
        prepare_gated_delta_inputs_float64,
        replay_array_content_sha256,
        residual_add_float64,
        rmsnorm_float64,
        sigmoid_float64,
        softmax_float64,
    )


EXPECTED_GRAPH_SHA256: Final[str] = (
    "0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d"
)
# The backend consumes the TSV map and embeds its byte hash in the manifest.
# The canonical JSON is separately pinned for provenance.  They encode the
# same frozen ordinal selection but are different files and hashes.
EXPECTED_CAPTURE_MAP_SHA256: Final[str] = (
    "2c91822a951bbc7d5f54a83e0d6b7257320724c64e061a7d2e1c9a819b43045b"
)
EXPECTED_CAPTURE_MAP_JSON_SHA256: Final[str] = (
    "af586ef6fec38ae61bcac5599d07b26d6e6f04f56d801af6426c7cbd21353909"
)
REPLAY_SCHEMA: Final[str] = "rankbounds-genuine-two-layer-replay-v2"
AUDIT_SCHEMA: Final[str] = "rankbounds-replay-boundary-audit-v2"
EVIDENCE_GRADE: Final[str] = "not_applicable_pre_gate_a_semantic_diagnostic"


class GenuineReplayError(RuntimeError):
    """The genuine replay cannot continue without guessing or resetting."""


class UnsupportedOrdinalError(GenuineReplayError):
    """An exact observed ordinal lacks an authenticated implementation."""

    def __init__(self, ordinal: int, name: str, operation: str, reason: str) -> None:
        super().__init__(
            f"unsupported replay operation at ordinal {ordinal} "
            f"({name!r}, {operation}): {reason}"
        )
        self.ordinal = ordinal
        self.tensor_name = name
        self.operation = operation
        self.reason = reason


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GenuineReplayError(message)


def _hex_sha256(value: object, field: str) -> str:
    _require(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value),
        f"{field} must be a lowercase hexadecimal SHA-256",
    )
    return str(value)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb", buffering=0) as stream:
        while True:
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class OrdinalRole:
    role: str
    ordinal: int
    name: str
    operation: str
    dtype: str
    shape: tuple[int, int, int, int]
    graph_identity_sha256: str
    layer: int | None


def _role(
    role: str,
    ordinal: int,
    name: str,
    operation: str,
    dtype: str,
    shape: tuple[int, int, int, int],
    identity: str,
    layer: int | None,
) -> OrdinalRole:
    return OrdinalRole(role, ordinal, name, operation, dtype, shape, identity, layer)


# Exact identities from the frozen graph-enumeration map.  Names alone are
# not selectors: duplicate RMSNorm/VIEW names are common in this graph.
_ROLES: Final[tuple[OrdinalRole, ...]] = (
    _role("suffix_entrance",3593,"l_out-37","ADD","f32",(2048,1,1,1),"6b57c18c090c668c0f57663bac3705181f91be393fbc0b52d464bff2c251841f",37),
    _role("l38_attn_norm",3595,"attn_norm-38","MUL","f32",(2048,1,1,1),"7016fddd874ea370f4cd4c58c9a4aabe40cc0c1cdc73f2f50bf3deaf79909d5d",38),
    _role("l38_conv_history",3603,"conv_states_reshaped-38","RESHAPE","f32",(3,8192,1,1),"6bebbac1f7e80d20fbfd70eb8108e664fdd94c1126d223e0d822b058e145eb5d",38),
    _role("l38_qkv_projection",3604,"node_3604","MUL_MAT","f32",(8192,1,1,1),"c5d4665c1d05f4d1c56466474ef6e4cb0ff7f1818c2684994e41628fe573d37f",38),
    _role("l38_conv_raw",3618,"conv_output_raw-38","SSM_CONV","f32",(8192,1,1,1),"31fb493b13823d6b9464cb005fd82107b6aaa391d5d75bd635143867e1d8ade5",38),
    _role("l38_query",3621,"q_conv_predelta-38","L2_NORM","f32",(128,16,1,1),"c37ac2550e5a39620c3b74d1cd6937c2efa927b8c9477846e65224a443f784e3",38),
    _role("l38_key",3623,"k_conv_predelta-38","L2_NORM","f32",(128,16,1,1),"c8099e702aeaffc29ce0c45db0d0f30ddcf948894a12f42aa7169143bd377695",38),
    _role("l38_value",3624,"v_conv_predelta-38","VIEW","f32",(128,32,1,1),"de0698bec51ee25a68704c71f673edeeaa348a705c74ec65851bf3bc38c4fd4b",38),
    _role("l38_log_decay",3629,"gate-38","MUL","f32",(32,1,1,1),"234f21ce146a6d25de72e57bf1cd03412fc0af3b07c63521b34e2f4ce6a0d06c",38),
    _role("l38_beta",3633,"beta_sigmoid-38","UNARY","f32",(1,32,1,1),"f99fdf1ab7a49b1ae4f3a8cb27b0d2f9561aa5fed899f9f67ad7e6c97bf4bdde",38),
    _role("l38_state_before",3634,"state_predelta-38","RESHAPE","f32",(128,128,32,1),"1913e2efc10bf96ab134f36d24590046929d58a39678984aae7ba81f58693061",38),
    _role("l38_state_after",3636,"new_state-38","VIEW","f32",(128,128,32,1),"204ffa6ee694ba0dcc7db09e8ecdedfbe3701cd9a80f251ab5e3a793639301d2",38),
    _role("l38_gdn_output",3639,"attn_output-38","VIEW","f32",(128,32,1,1),"3b017f2f8871b72cee23592b43929a3326fc9de71eec1bab685269d4dc56ac99",38),
    _role("l38_gdn_norm",3641,"node_3641","MUL","f32",(128,32,1,1),"d4db33ad6158d92f1aa6d589207124334408c0be68fb47c848d95f8d576c1a2b",38),
    _role("l38_z",3642,"z-38","MUL_MAT","f32",(4096,1,1,1),"82af6e216fe84fa3ee57d6b4655b9f18b99e0406cc3684b543178c6296eb673a",38),
    _role("l38_gdn_gated",3645,"node_3645","MUL","f32",(128,32,1,1),"66222ab839d5c00a122f2f24b870ab0a5fff93af29c289955fb97e9417e4e990",None),
    _role("l38_attention_output",3647,"linear_attn_out-38","MUL_MAT","f32",(2048,1,1,1),"4e9270c28d3dbee29226e923636ce6cd3b12312c19892582a889693c2185c54c",38),
    _role("l38_attention_residual",3649,"attn_residual-38","ADD","f32",(2048,1,1,1),"d0a46a0868065db43f7ba8cbba6d895d5c0355b08cff999d30980daee2e42d90",38),
    _role("l38_moe_input",3651,"attn_post_norm-38","MUL","f32",(2048,1,1,1),"43ebf04a1db8bff68a1b9b9fc974fc49cc91f39c6d9c9f054e089139118238ec",38),
    _role("l38_router_logits",3652,"ffn_moe_logits-38","MUL_MAT","f32",(256,1,1,1),"541477ef0dad7d6b3f37da67b4a01e729a639b68add79bb450063e9f49d7966a",38),
    _role("l38_router_probs",3653,"ffn_moe_probs-38","SOFT_MAX","f32",(256,1,1,1),"b9fc2212520918574b2bea8ccf42738f76611def7df8074c6db9761599979903",38),
    _role("l38_route",3656,"ffn_moe_topk-38","VIEW","i32",(8,1,1,1),"d16c97468de3cae79b154f76c98cf0fc37fc898b41333e4564450fedd4b1878e",38),
    _role("l38_route_weights",3661,"ffn_moe_weights_norm-38","DIV","f32",(8,1,1,1),"90d556a73b9d11eed7859b1adc61aa9d916c1dbe07f25c5c2ab39fff579611ca",38),
    _role("l38_routed_gate",3664,"ffn_moe_gate-38","MUL_MAT_ID","f32",(512,8,1,1),"4b17f51db485f2015cc45876b1bce84a65b4c7b3e10fabbce4a71b401c5c0569",38),
    _role("l38_routed_up",3665,"ffn_moe_up-38","MUL_MAT_ID","f32",(512,8,1,1),"ac11c8f9732a47ec58541254832eb9a5d47f3cfabb52b26df99326c8144c6d49",38),
    _role("l38_routed_swiglu",3666,"ffn_moe_swiglu-38","GLU","f32",(512,8,1,1),"9918700e92d3db61cf94f21ac0c561059448157f035f335ee39ea9c1febfe98d",38),
    _role("l38_routed_down",3667,"ffn_moe_down-38","MUL_MAT_ID","f32",(2048,8,1,1),"e53de1c2865be37e3748fea67d253312d61bdb7496211f63fe6d60566b0b2874",38),
    _role("l38_routed_aggregate",3683,"ffn_moe_out-38","ADD","f32",(2048,1,1,1),"21bda2aa2a3ec76d4f3db41a4318d3069187f174c91f56abdff0d2b63243fec3",38),
    _role("l38_shared_gate",3684,"ffn_gate-38","MUL_MAT","f32",(512,1,1,1),"4c831aba29bc6df663b9b93ef09c9f5b9dcee70ad44643d0e2e84c942e2ea2cd",38),
    _role("l38_shared_up",3685,"ffn_up-38","MUL_MAT","f32",(512,1,1,1),"93c34cd33545b24629e03f290668c8d112df94fda47076b868a247ac3f4bee38",38),
    _role("l38_shared_swiglu",3686,"ffn_swiglu-38","GLU","f32",(512,1,1,1),"7a59fb9a1f113975008061b70c0686af336c84a0040850626649c6fa08d16cc5",38),
    _role("l38_shared_down",3687,"ffn_shexp-38","MUL_MAT","f32",(2048,1,1,1),"6554c5c34d227249d0ec6a2d869e833d02e41d49a5fc29ffb165ac0626b3b87c",38),
    _role("l38_shared_gate_scalar",3689,"shared_expert_gate_sigmoid-38","UNARY","f32",(1,1,1,1),"b78160810446086e9946fa27f33e035bf4bcfa4a4d7a18fb9a4a000e140c0415",38),
    _role("l38_shared_gated",3690,"ffn_shexp_gated-38","MUL","f32",(2048,1,1,1),"07b6cfc87df537946e83e594bd058ab6e7daf7f3d300de63caee9c7606a8e91b",38),
    _role("l38_moe_output",3691,"ffn_out-38","ADD","f32",(2048,1,1,1),"9fbc0b906df4f06f9d0ce77574874efd11f1609a711722e676c1a2abdbafeb1e",38),
    _role("l38_output",3692,"l_out-38","ADD","f32",(2048,1,1,1),"696823078233d438aec48c90d887fb5b98c21bf635ffcda6531ac3f872f3751b",38),
    _role("l39_attn_norm",3694,"attn_norm-39","MUL","f32",(2048,1,1,1),"c205f865c6734f5dcd665e448c84a0fdcda2d3b19edc58886663d8e9ad6c968e",39),
    _role("l39_joint_q_gate",3695,"Qcur_full-39","MUL_MAT","f32",(8192,1,1,1),"f52bb17af36443e8fc1e2c8212aa0d61af6288dcf264a506b4455c0809455ed6",39),
    _role("l39_query_pre_rope",3698,"Qcur_normed-39","MUL","f32",(256,16,1,1),"97f9851d230762e48e0a809b9932a8ce43c882ff226fdcd36311f868334992da",39),
    _role("l39_query_post_rope",3699,"Qcur-39","ROPE","f32",(256,16,1,1),"e4f56968a44e091cde61ab1acb81bddebabcc532002ea92ee1cd9a1c34f6c2e6",39),
    _role("l39_value",3700,"Vcur-39","MUL_MAT","f32",(512,1,1,1),"2af2f6e0f652793dd9d989ce2766685cd109577df4c220d148a2355a868ee880",39),
    _role("l39_key",3702,"Kcur-39","MUL_MAT","f32",(512,1,1,1),"9c6d55fe58d026bd63433c84c9885bf577e773c6c4148006beb5a3569b0b2ba1",39),
    _role("l39_key_pre_rope",3705,"Kcur_normed-39","MUL","f32",(256,2,1,1),"53eb2a7f176ee166d300b56507ad6ed84a8d9a40d051245aeb73b903eaf78c07",39),
    _role("l39_key_post_rope",3706,"Kcur-39","ROPE","f32",(256,2,1,1),"dfa551959b5aebb7c2eb2522043ae39c8e76963471c61ee9f46e955392f7f8fb",39),
    _role("l39_value_cache_after",3713,"cache_v_l39 (view)","VIEW","f16",(256,2,256,1),"e08c1f2a2c459845f94a7b8ba62aac205d07420f10b254bd63fa6b646201933f",None),
    _role("l39_key_cache_after",3715,"cache_k_l39 (view)","VIEW","f16",(256,2,256,1),"ac9a0d1924bb2eb71bff6a82c30891534b0b42f18e3a893e21284f6ee3f09dda",None),
    _role("l39_attention_scores",3719,"kq-39","MUL_MAT","f32",(256,1,16,1),"a3f6a3fcd1055196476581431f637f708dda248c5072ebcafecaea325027b170",39),
    _role("l39_attention_probs",3720,"kq_soft_max-39","SOFT_MAX","f32",(256,1,16,1),"7fcf1db72258ff9c3ab47466dc44885004a8022f52cedd6b031f99e7a1e7bc52",39),
    _role("l39_attention_pregate",3723,"attn_pregate-39","CONT","f32",(4096,1,1,1),"3727821c19b477fa0cd4e16ceb61a04449ed2cc5a9cfc3828aac092782bf778e",39),
    _role("l39_gate_sigmoid",3726,"gate_sigmoid-39","UNARY","f32",(4096,1,1,1),"bd715cad82dd1353a719aee1b97a0335aa19aa9d7dd58abc3b8c3052a3e1745d",39),
    _role("l39_attention_gated",3727,"attn_gated-39","MUL","f32",(4096,1,1,1),"465691298ed6b46d1ccd02173d27836f0ce8ce708fb52378537ec7838d42eab4",39),
    _role("l39_attention_output",3728,"attn_output-39","MUL_MAT","f32",(2048,1,1,1),"4e9b71471cbfb3b50985d48f9fc35d79663eeb03e692eb0a8828abd78c8c0a63",39),
    _role("l39_attention_residual",3729,"attn_residual-39","ADD","f32",(2048,1,1,1),"0839a9292805060e0987cf9b6c6ef8969c8f28b4ee0bee8fd642e896c46ddd9f",39),
    _role("l39_moe_input",3731,"attn_post_norm-39","MUL","f32",(2048,1,1,1),"8e14bbd91b961d331a6b2297a7edb026d5421988c1c2f4346b95acef1a2388f2",39),
    _role("l39_router_logits",3732,"ffn_moe_logits-39","MUL_MAT","f32",(256,1,1,1),"0016047805d81438925af8fe3e226b2806d267f75153ffbac37c480a33d1ab48",39),
    _role("l39_router_probs",3733,"ffn_moe_probs-39","SOFT_MAX","f32",(256,1,1,1),"44abcd7d0174052bb83c1911bab5bd2ad54fc8cec632aed74abfaac130129555",39),
    _role("l39_route",3736,"ffn_moe_topk-39","VIEW","i32",(8,1,1,1),"5f036dbe5d321a0d047a15ca298039a8ad4126af7c5b9730ca61a8f004428c41",39),
    _role("l39_route_weights",3741,"ffn_moe_weights_norm-39","DIV","f32",(8,1,1,1),"5a177fdd1fb8aa1d5e4211a0aa595e303059c55ffd5b5f6b7d683988440b7baa",39),
    _role("l39_routed_gate",3744,"ffn_moe_gate-39","MUL_MAT_ID","f32",(512,8,1,1),"d8d84e7588a97ad04290a295382e36c589847b306eb250d667e91478ecc31823",39),
    _role("l39_routed_up",3745,"ffn_moe_up-39","MUL_MAT_ID","f32",(512,8,1,1),"c9081db1ba7a90088f1597dbadf9ac00ce6e1d8921046b8dca1b28142aec152e",39),
    _role("l39_routed_swiglu",3746,"ffn_moe_swiglu-39","GLU","f32",(512,8,1,1),"5c1cce25d36e2bb97ac8d68abdf107d7aa09a181bc229bd8a6e385a1b8e782d1",39),
    _role("l39_routed_down",3747,"ffn_moe_down-39","MUL_MAT_ID","f32",(2048,8,1,1),"c6bcf7adc054286127802d359f23089e225d14369814b5c02b289c514d62adc6",39),
    _role("l39_routed_aggregate",3763,"ffn_moe_out-39","ADD","f32",(2048,1,1,1),"a5279d8c710cf0512770805584ccc788637a44fa291a72275cd1d45b620ab704",39),
    _role("l39_shared_gate",3764,"ffn_gate-39","MUL_MAT","f32",(512,1,1,1),"c817464fef83e5b1dbc0c8b0a58d983936970da8c9bacd7edd546aa497452c69",39),
    _role("l39_shared_up",3765,"ffn_up-39","MUL_MAT","f32",(512,1,1,1),"f655cd89831eae16b2e19415c0757536ba4c84382d92f48bd63fa42b31568d96",39),
    _role("l39_shared_swiglu",3766,"ffn_swiglu-39","GLU","f32",(512,1,1,1),"0e7f6bd7cc0d14a6e76d3afb54c3770497e9e77a7a16cbd24c86df850084b2b7",39),
    _role("l39_shared_down",3767,"ffn_shexp-39","MUL_MAT","f32",(2048,1,1,1),"857f3c22cdc1c326e5da36f9ce046e4f535dab179d073f26bde0430522fac1b7",39),
    _role("l39_shared_gate_scalar",3769,"shared_expert_gate_sigmoid-39","UNARY","f32",(1,1,1,1),"769b10e4e43bd33e7c18b11e2849708c126d224003ba898ade0c95653cf1efb7",39),
    _role("l39_shared_gated",3770,"ffn_shexp_gated-39","MUL","f32",(2048,1,1,1),"a5f9dbe58db18749dca98031eee2e5b57fd39590e780b2b0076d65b631220cef",39),
    _role("l39_moe_output",3771,"ffn_out-39","ADD","f32",(2048,1,1,1),"c63718b51030fc7a3c4ca477145f6b9e2678e9defeb791ddf26d7d9e81360128",39),
    _role("final_hidden",3772,"l_out-39","ADD","f32",(2048,1,1,1),"e0e7098b3a5912298cf92ce44686c6e46f56192f59786c8f3001493d41ff5b76",39),
    _role("final_normalized",3774,"h_nextn","MUL","f32",(2048,1,1,1),"fc0f0763e37ec936c235b31a921ddda62bdc48dac2d6cd1e1cae5faa345bcf94",None),
    _role("final_logits",3776,"result_output","MUL_MAT","f32",(248320,1,1,1),"1daf7106a30c25f8e96e52702ae64a5909be2ffbd20ef3561e887ff6d694dd8e",None),
)
ORDINAL_ROLES: Final[Mapping[str, OrdinalRole]] = MappingProxyType(
    {item.role: item for item in _ROLES}
)


@dataclass(frozen=True)
class ArithmeticMetadata:
    architecture: str
    hidden_width: int
    vocabulary_rows: int
    expert_count: int
    selected_experts: int
    expert_width: int
    query_heads: int
    kv_heads: int
    attention_head_width: int
    attention_scale: float
    attention_scale_source: str
    rms_epsilon: float
    rope_dimension_count: int
    rope_dimension_sections: tuple[int, int, int, int]
    rope_frequency_base: float
    gdn_key_heads: int
    gdn_value_heads: int
    gdn_head_width: int
    gdn_conv_kernel: int
    gdn_l2_epsilon: float
    gguf_access: str
    q8_dequantization: str
    continuous_accumulation: str
    empirical_backend: str


def authenticate_arithmetic_metadata(index: GGUFIndex) -> ArithmeticMetadata:
    """Bind the precise geometry and scalar constants used by this driver."""

    validation = validate_qwen35moe_geometry(index, QwenGeometryExpectations())
    metadata = index.metadata

    def exact(key: str, expected: object) -> object:
        observed = metadata.get(key)
        _require(observed == expected, f"GGUF metadata mismatch for {key}: {observed!r}")
        return observed

    exact("general.architecture", "qwen35moe")
    exact("qwen35moe.attention.head_count", 16)
    exact("qwen35moe.attention.head_count_kv", 2)
    exact("qwen35moe.attention.key_length", 256)
    exact("qwen35moe.attention.value_length", 256)
    exact("qwen35moe.rope.dimension_count", 64)
    exact("qwen35moe.rope.freq_base", 10_000_000.0)
    sections_value = metadata.get("qwen35moe.rope.dimension_sections")
    sections = tuple(getattr(sections_value, "values", ()) or ())
    _require(sections == (11, 11, 10, 0), "GGUF IMRoPE sections differ from the pinned graph")
    epsilon = float(metadata.get("qwen35moe.attention.layer_norm_rms_epsilon"))
    _require(
        epsilon == float(np.float32(1e-6)),
        "GGUF RMS epsilon differs from the pinned float32 value",
    )
    scale_key = "qwen35moe.attention.scale"
    scale_override = metadata.get(scale_key)
    if scale_override is None or float(scale_override) == 0.0:
        attention_scale = 1.0 / sqrt(256.0)
        attention_scale_source = "authenticated_absent_or_zero_override_inverse_sqrt_key_length"
    else:
        attention_scale = float(scale_override)
        _require(
            np.isfinite(attention_scale) and attention_scale > 0.0,
            "GGUF attention-scale override must be finite and positive",
        )
        attention_scale_source = "authenticated_explicit_gguf_override"
    return ArithmeticMetadata(
        architecture=validation.architecture,
        hidden_width=validation.hidden_width,
        vocabulary_rows=validation.vocabulary_rows,
        expert_count=validation.experts,
        selected_experts=validation.selected_experts,
        expert_width=validation.expert_intermediate_width,
        query_heads=16,
        kv_heads=2,
        attention_head_width=256,
        attention_scale=attention_scale,
        attention_scale_source=attention_scale_source,
        rms_epsilon=epsilon,
        rope_dimension_count=64,
        rope_dimension_sections=(11, 11, 10, 0),
        rope_frequency_base=10_000_000.0,
        gdn_key_heads=16,
        gdn_value_heads=32,
        gdn_head_width=128,
        gdn_conv_kernel=4,
        # Pinned qwen35moe.cpp passes f_norm_rms_eps to both q/k L2_NORM
        # operations; this is the authenticated float32 1e-6, not zero.
        gdn_l2_epsilon=epsilon,
        gguf_access="read_only_file_backed_mmap_bounded_rows",
        q8_dequantization="ggml_q8_0_fp16_scale_times_signed_int8_code",
        continuous_accumulation="numpy_float64_matvec_not_backend_rounding_model",
        empirical_backend="captured_llama_cpp_float32_boundaries",
    )


def _graph_identity(tensor: Any) -> str:
    metadata = tensor.metadata
    identity = metadata.identity
    return GraphTensorIdentity(
        local_graph_ordinal=identity.local_graph_ordinal,
        name=identity.name,
        operation=identity.operation,
        dtype=identity.dtype,
        shape=identity.shape,
        byte_strides=identity.byte_strides,
        sources=identity.sources,
        byte_count=metadata.byte_count,
        layer=metadata.layer,
    ).graph_identity_sha256


def authenticate_ordinal_roles(capture: AssembledRawCapture, token_position: int) -> None:
    """Authenticate every ordinal consumed by the top-level replay."""

    for spec in _ROLES:
        tensor = capture.require_ordinal(token_position, spec.ordinal)
        identity = tensor.metadata.identity
        observed = (
            identity.name,
            identity.operation,
            identity.dtype,
            identity.shape,
            tensor.metadata.layer,
            _graph_identity(tensor),
        )
        expected = (
            spec.name,
            spec.operation,
            spec.dtype,
            spec.shape,
            spec.layer,
            spec.graph_identity_sha256,
        )
        if observed != expected:
            raise UnsupportedOrdinalError(
                spec.ordinal,
                identity.name,
                identity.operation,
                f"frozen role {spec.role!r} identity differs: expected={expected!r}, observed={observed!r}",
            )


def _squeeze_ggml(value: object, *, role: str) -> np.ndarray:
    array = np.asarray(value)
    while array.ndim > 1 and array.shape[-1] == 1:
        array = np.squeeze(array, axis=-1)
    _require(array.size > 0, f"{role} is empty")
    return array


def ggml_vector(value: object, *, role: str) -> np.ndarray:
    array = _squeeze_ggml(value, role=role)
    _require(array.ndim == 1, f"{role} is not a GGML vector")
    return np.asarray(array)


def ggml_ne1_singleton_vector(value: object, *, role: str) -> np.ndarray:
    """Decode exact ``[ne0=1, ne1=N, ne2=1, ne3=1]`` vector storage.

    Some one-token control tensors retain their token axis as ``ne0=1`` and
    carry the logical vector along ``ne1``.  This adapter is deliberately not
    a blanket singleton squeeze: every other axis must be exactly one, so a
    matrix or batched tensor cannot silently become a vector.
    """

    array = np.asarray(value)
    _require(
        array.ndim == 4
        and array.shape[0] == 1
        and array.shape[1] > 0
        and array.shape[2:] == (1, 1),
        f"{role} is not exact GGML [1,N,1,1] singleton-axis vector storage",
    )
    return np.asarray(array[0, :, 0, 0])


def ggml_ne0_ne1_to_rows(value: object, *, role: str) -> np.ndarray:
    """Convert captured ``[ne0, ne1, 1, 1]`` to ``[ne1, ne0]``."""

    array = _squeeze_ggml(value, role=role)
    _require(array.ndim == 2, f"{role} is not a two-axis GGML tensor")
    return np.asarray(array).T


def ggml_heads(value: object, *, role: str) -> np.ndarray:
    return ggml_ne0_ne1_to_rows(value, role=role)


def ggml_gdn_state(value: object, *, role: str) -> np.ndarray:
    """Convert raw ``[i,j,head]`` axes to captured-kernel ``[head,j,i]``."""

    array = _squeeze_ggml(value, role=role)
    _require(array.ndim == 3, f"{role} is not a three-axis GDN state")
    result = np.transpose(array, (2, 1, 0))
    _require(result.shape[1] == result.shape[2], f"{role} state is not square")
    return result


_L39_CACHE_SHAPE: Final[tuple[int, int, int, int]] = (256, 2, 256, 1)
_L39_KEY_CACHE_STRIDES: Final[tuple[int, int, int, int]] = (
    2, 512, 1024, 524_288,
)
_L39_VALUE_CACHE_STRIDES: Final[tuple[int, int, int, int]] = (
    2, 262_144, 1024, 524_288,
)


def _authenticated_l39_cache_array(
    value: object,
    *,
    role: str,
    byte_strides: Sequence[int],
    expected_byte_strides: tuple[int, int, int, int],
) -> np.ndarray:
    """Bind a cache decoder to the captured VIEW's exact affine layout."""

    array = np.asarray(value)
    _require(
        array.shape == _L39_CACHE_SHAPE,
        f"{role} shape differs from the authenticated layer-39 cache VIEW",
    )
    _require(array.dtype == np.dtype("<f2"), f"{role} must be captured f16")
    observed_strides = tuple(int(item) for item in byte_strides)
    _require(
        observed_strides == expected_byte_strides,
        f"{role} byte strides differ from the authenticated layer-39 cache VIEW: "
        f"{observed_strides}",
    )
    return array[:, :, :, 0]


def ggml_layer39_key_cache(
    value: object, *, role: str, byte_strides: Sequence[int]
) -> np.ndarray:
    """Decode key VIEW ``[width,head,token]`` as ``[head,token,width]``."""

    raw = _authenticated_l39_cache_array(
        value,
        role=role,
        byte_strides=byte_strides,
        expected_byte_strides=_L39_KEY_CACHE_STRIDES,
    )
    return np.transpose(raw, (1, 2, 0))


def ggml_layer39_value_cache(
    value: object, *, role: str, byte_strides: Sequence[int]
) -> np.ndarray:
    """Decode value VIEW ``[token,head,width]`` as ``[head,token,width]``."""

    raw = _authenticated_l39_cache_array(
        value,
        role=role,
        byte_strides=byte_strides,
        expected_byte_strides=_L39_VALUE_CACHE_STRIDES,
    )
    return np.transpose(raw, (1, 0, 2))


def ggml_attention_probabilities(value: object, *, role: str) -> np.ndarray:
    """Convert raw ``[capacity,1,q_head]`` to ``[q_head,capacity]``."""

    array = _squeeze_ggml(value, role=role)
    if array.ndim == 3:
        _require(array.shape[1] == 1, f"{role} token axis must be one")
        return np.transpose(array, (2, 1, 0))[:, 0, :]
    _require(array.ndim == 2, f"{role} has unsupported attention axes")
    return array.T


def ggml_attention_scores(value: object, *, role: str) -> np.ndarray:
    """Decode raw GGML QK scores as ``[query_head, cache_token]``."""

    return ggml_attention_probabilities(value, role=role)


def attention_qk_scores_float64(
    query_heads: object, key_cache: object
) -> np.ndarray:
    """Compute the observed unscaled GQA QK operand in continuous float64."""

    query = np.asarray(query_heads, dtype=np.float64)
    keys = np.asarray(key_cache, dtype=np.float64)
    _require(query.ndim == 2, "attention query must be [query_head,width]")
    _require(keys.ndim == 3, "attention key cache must be [kv_head,token,width]")
    _require(
        query.shape[1] == keys.shape[2]
        and query.shape[0] % keys.shape[0] == 0,
        "attention QK geometry differs from grouped-query attention",
    )
    group_size = query.shape[0] // keys.shape[0]
    scores = np.empty((query.shape[0], keys.shape[1]), dtype=np.float64)
    for query_head in range(query.shape[0]):
        scores[query_head] = keys[query_head // group_size] @ query[query_head]
    _require(np.all(np.isfinite(scores)), "continuous attention QK scores are nonfinite")
    return scores


def softmax_ext_from_exact_operand_float64(
    scores: object, additive_mask: object, *, scale: float
) -> np.ndarray:
    """Replay SOFT_MAX_EXT from its exact captured QK operand.

    This helper identifies the ordinal-3720 operation only. It must never be
    substituted into the propagated attention path.
    """

    raw_scores = np.asarray(scores, dtype=np.float64)
    _require(raw_scores.ndim == 2, "captured QK operand must be [head,token]")
    attention_scale = float(scale)
    _require(
        np.isfinite(attention_scale) and attention_scale > 0.0,
        "attention softmax scale must be finite and positive",
    )
    raw_mask = np.asarray(additive_mask, dtype=np.float64)
    if raw_mask.shape == (raw_scores.shape[1],):
        mask = np.broadcast_to(raw_mask, raw_scores.shape)
    else:
        _require(raw_mask.shape == raw_scores.shape, "attention softmax mask shape differs")
        mask = raw_mask
    _require(
        not np.any(np.isnan(mask)) and not np.any(mask == np.inf),
        "attention softmax mask may contain finite values or -inf only",
    )
    logits = raw_scores * attention_scale + mask
    _require(
        np.all(np.any(np.isfinite(logits), axis=1)),
        "attention softmax contains a fully masked row",
    )
    maxima = np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(logits - maxima)
    denominators = np.sum(exponentials, axis=1, keepdims=True, dtype=np.float64)
    _require(
        np.all(np.isfinite(denominators)) and np.all(denominators > 0.0),
        "attention softmax denominator is invalid",
    )
    probabilities = exponentials / denominators
    _require(np.all(np.isfinite(probabilities)), "attention softmax output is nonfinite")
    return probabilities


def split_layer39_joint_q_gate(
    value: object, *, query_heads: int, head_width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the pinned per-head strided VIEWs at ordinals 3696/3724.

    ``qwen35moe.cpp`` gives both views a head stride of
    ``2*head_width*sizeof(float)``.  Q has offset zero and gate has offset
    ``head_width*sizeof(float)``.  Every head block is consequently
    ``[Q_256, gate_256]``; global halves are a different graph.
    """

    joint = np.asarray(value, dtype=np.float64)
    _require(joint.ndim == 1, "layer-39 joint Q/gate projection must be a vector")
    half = query_heads * head_width
    _require(joint.size == 2 * half, "layer-39 joint Q/gate width differs from observed graph")
    per_head = joint.reshape(query_heads, 2, head_width)
    return per_head[:, 0, :].copy(), per_head[:, 1, :].copy()


def verify_observed_rope_semantics(
    captured_pre: object,
    captured_post: object,
    contract: AuthenticatedRoPEInputs,
    *,
    ordinal: int,
    name: str,
) -> None:
    """Reject a derived RoPE convention that does not fit captured boundaries.

    This check is an operation-identification guard, not a universal error
    bound.  The allowance covers float32 transcendental/rounding differences;
    a wrong pairing, position, section, or frequency convention exceeds it by
    orders of magnitude on the nonzero smoke position.
    """

    expected = _apply_rope_contract(np.asarray(captured_pre), contract)
    observed = np.asarray(captured_post)
    comparison = compare_captured_boundary(
        observed,
        expected,
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )
    if comparison.absolute_error_max > 2.0e-5 or comparison.float32_ulp_max > 256:
        raise UnsupportedOrdinalError(
            ordinal,
            name,
            "ROPE",
            "pinned text-IMRoPE convention failed the captured pre/post operation audit "
            f"(abs_max={comparison.absolute_error_max:.9g}, ulp_max={comparison.float32_ulp_max})",
        )


class TensorReader(Protocol):
    index: GGUFIndex

    def read_vector(self, tensor_name: str, *, dtype: Any = np.float64) -> np.ndarray: ...
    def matvec_chunked(
        self,
        tensor_name: str,
        input_value: object,
        *,
        rows_per_chunk: int = 128,
        expert: int | None = None,
        dtype: Any = np.float64,
    ) -> np.ndarray: ...
    def expert_matvec_chunked(
        self,
        layer: int,
        expert: int,
        projection: str,
        input_value: object,
        *,
        rows_per_chunk: int = 128,
        dtype: Any = np.float64,
    ) -> np.ndarray: ...
    def read_rows(
        self,
        tensor_name: str,
        start: int,
        stop: int,
        *,
        expert: int | None = None,
        dtype: Any = np.float64,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class BoundarySemanticSentinel:
    maximum_absolute_error: float
    rationale: str


_DIRECT_AUDIT_ROLES: Final[tuple[str, ...]] = (
    "l38_attn_norm", "l38_qkv_projection", "l38_conv_raw", "l38_query",
    "l38_key", "l38_value", "l38_log_decay", "l38_beta",
    "l38_gdn_output", "l38_state_after", "l38_z", "l38_gdn_norm",
    "l38_gdn_gated", "l38_attention_output", "l38_attention_residual",
    "l38_moe_input", "l38_output", "l39_attn_norm", "l39_joint_q_gate",
    "l39_query_pre_rope", "l39_value", "l39_key", "l39_key_pre_rope",
    "l39_query_post_rope", "l39_key_post_rope", "l39_attention_scores",
    "l39_attention_probs",
    "l39_attention_pregate", "l39_gate_sigmoid", "l39_attention_gated",
    "l39_attention_output", "l39_attention_residual", "l39_moe_input",
    "final_hidden", "final_normalized",
)
_MOE_AUDIT_SUFFIXES: Final[tuple[str, ...]] = (
    "router_logits", "router_probs", "route_weights", "routed_gate",
    "routed_up", "routed_swiglu", "routed_down", "routed_aggregate",
    "shared_gate", "shared_up", "shared_swiglu", "shared_down",
    "shared_gate_scalar", "shared_gated", "moe_output",
)
EXPECTED_BOUNDARY_AUDIT_ROLES: Final[tuple[str, ...]] = (
    *_DIRECT_AUDIT_ROLES,
    *(f"l38_{suffix}" for suffix in _MOE_AUDIT_SUFFIXES),
    *(f"l39_{suffix}" for suffix in _MOE_AUDIT_SUFFIXES),
    "l39_attention_probs_exact_captured_operand_operation_check",
    "final_logits_requested_rows",
)


def _frozen_boundary_semantic_sentinels() -> Mapping[str, BoundarySemanticSentinel]:
    # These are gross semantic sentinels, not replay-agreement tolerances and
    # not arithmetic enclosures. Q8_0
    # weights are dequantized identically but NumPy float64 and llama.cpp
    # float32/quantized-activation accumulation are distinct contracts.  The
    # limits are intentionally generous enough for those rounding differences
    # while rejecting wrong axes, wrong nonlinearities, reset paths, and other
    # order-one graph mistakes before an output can be authorized.
    default = BoundarySemanticSentinel(
        2.0,
        "gross-error sentinel for continuous-Q8 float64 versus empirical backend accumulation",
    )
    result = {role: default for role in EXPECTED_BOUNDARY_AUDIT_ROLES}
    for role in (
        "l38_router_probs", "l39_router_probs", "l38_route_weights",
        "l39_route_weights", "l39_attention_probs",
    ):
        result[role] = BoundarySemanticSentinel(
            0.02, "bounded probability/normalized-weight graph boundary"
        )
    for role in (
        "l38_beta", "l38_shared_gate_scalar", "l39_gate_sigmoid",
        "l39_shared_gate_scalar",
    ):
        result[role] = BoundarySemanticSentinel(
            0.05, "bounded sigmoid boundary; order-one errors are impossible under the observed graph"
        )
    for role in (
        "l38_query", "l38_key", "l39_query_pre_rope", "l39_key_pre_rope",
        "l39_query_post_rope", "l39_key_post_rope",
    ):
        result[role] = BoundarySemanticSentinel(
            0.10, "unit/RMS-normalized head boundary with pinned axis and RoPE semantics"
        )
    for role in (
        "l38_attn_norm", "l38_gdn_norm", "l38_moe_input",
        "l39_attn_norm", "l39_moe_input", "final_normalized",
    ):
        result[role] = BoundarySemanticSentinel(
            0.50, "RMS-normalized activation boundary"
        )
    result["l38_state_after"] = BoundarySemanticSentinel(
        1.0, "one-token recurrent update from an exact authenticated entrance state"
    )
    result["l39_attention_probs_exact_captured_operand_operation_check"] = (
        BoundarySemanticSentinel(
            2.0e-5,
            "exact captured QK-operand SOFT_MAX scale/mask identity check; only transcendental/rounding differences remain",
        )
    )
    return MappingProxyType(result)


BOUNDARY_SEMANTIC_SENTINELS: Final[Mapping[str, BoundarySemanticSentinel]] = (
    _frozen_boundary_semantic_sentinels()
)


def _comparison_metrics_are_finite(comparison: BoundaryComparison) -> bool:
    for field, value in asdict(comparison).items():
        if field in {"replay_contract", "evidence"}:
            continue
        if isinstance(value, (int, float)) and not np.isfinite(float(value)):
            return False
    return True


def _comparison_scale_telemetry_is_consistent(comparison: BoundaryComparison) -> bool:
    """Recheck derived telemetry before a boundary may enter a sealed result."""

    if (
        isinstance(comparison.element_count, bool)
        or not isinstance(comparison.element_count, int)
        or comparison.element_count <= 0
    ):
        return False
    nonnegative = (
        comparison.captured_absolute_max,
        comparison.replayed_absolute_max,
        comparison.captured_l2_norm,
        comparison.replayed_l2_norm,
        comparison.error_l2_norm,
        comparison.captured_root_mean_square,
        comparison.replayed_root_mean_square,
        comparison.error_root_mean_square,
        comparison.normalized_root_mean_square_error,
        comparison.max_error_over_max_one_captured_absolute_max,
        comparison.absolute_error_max,
    )
    if any(value < 0.0 for value in nonnegative):
        return False

    root_count = sqrt(float(comparison.element_count))

    def close(left: float, right: float) -> bool:
        return bool(np.isclose(left, right, rtol=1e-12, atol=1e-15))

    if not all((
        close(
            comparison.captured_root_mean_square,
            comparison.captured_l2_norm / root_count,
        ),
        close(
            comparison.replayed_root_mean_square,
            comparison.replayed_l2_norm / root_count,
        ),
        close(
            comparison.error_root_mean_square,
            comparison.error_l2_norm / root_count,
        ),
        close(
            comparison.normalized_root_mean_square_error,
            comparison.error_root_mean_square
            / max(1.0, comparison.captured_root_mean_square),
        ),
        close(
            comparison.max_error_over_max_one_captured_absolute_max,
            comparison.absolute_error_max
            / max(1.0, comparison.captured_absolute_max),
        ),
    )):
        return False
    if (
        comparison.captured_absolute_max > comparison.captured_l2_norm + 1e-15
        or comparison.replayed_absolute_max > comparison.replayed_l2_norm + 1e-15
        or comparison.absolute_error_max > comparison.error_l2_norm + 1e-15
    ):
        return False
    relative_defined = comparison.captured_l2_norm > 0.0
    if comparison.relative_l2_error_defined is not relative_defined:
        return False
    if relative_defined:
        return (
            comparison.relative_l2_error is not None
            and comparison.relative_l2_error >= 0.0
            and close(
                comparison.relative_l2_error,
                comparison.error_l2_norm / comparison.captured_l2_norm,
            )
        )
    return comparison.relative_l2_error is None


def semantic_sentinel_boundary_audit(
    *,
    role: str,
    ordinal: int,
    layer: int | None,
    operation: str,
    comparison: BoundaryComparison,
) -> "BoundaryAudit":
    threshold = BOUNDARY_SEMANTIC_SENTINELS.get(role)
    if threshold is None:
        raise UnsupportedOrdinalError(
            ordinal, role, operation, "boundary has no frozen validation threshold"
        )
    if not _comparison_metrics_are_finite(comparison):
        raise UnsupportedOrdinalError(
            ordinal, role, operation, "boundary comparison contains NaN or infinity"
        )
    if not _comparison_scale_telemetry_is_consistent(comparison):
        raise UnsupportedOrdinalError(
            ordinal, role, operation, "boundary scale-aware telemetry is inconsistent"
        )
    if comparison.absolute_error_max > threshold.maximum_absolute_error:
        raise UnsupportedOrdinalError(
            ordinal,
            role,
            operation,
            "continuous/backend mismatch exceeded the frozen gross semantic sentinel "
            f"(abs_max={comparison.absolute_error_max:.9g}, "
            f"allowed={threshold.maximum_absolute_error:.9g}; {threshold.rationale})",
        )
    return BoundaryAudit(
        role=role,
        ordinal=ordinal,
        layer=layer,
        operation=operation,
        captured_contract=ArithmeticContract.CAPTURED_EMPIRICAL_BACKEND.value,
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64.value,
        comparison=comparison,
        maximum_semantic_sentinel_absolute_error=threshold.maximum_absolute_error,
        semantic_sentinel_rationale=threshold.rationale,
        semantic_sentinel_status="pass",
    )


@dataclass(frozen=True)
class BoundaryAudit:
    role: str
    ordinal: int
    layer: int | None
    operation: str
    captured_contract: str
    replay_contract: str
    comparison: BoundaryComparison
    maximum_semantic_sentinel_absolute_error: float
    semantic_sentinel_rationale: str
    semantic_sentinel_status: str

    def to_mapping(self) -> dict[str, Any]:
        result = {
            "schema": AUDIT_SCHEMA,
            "role": self.role,
            "ordinal": self.ordinal,
            "layer": self.layer,
            "operation": self.operation,
            "captured_contract": self.captured_contract,
            "replay_contract": self.replay_contract,
            "maximum_semantic_sentinel_absolute_error": (
                self.maximum_semantic_sentinel_absolute_error
            ),
            "semantic_sentinel_rationale": self.semantic_sentinel_rationale,
            "semantic_sentinel_status": self.semantic_sentinel_status,
        }
        result.update(self.comparison.to_mapping())
        return result


def validate_semantic_sentinel_inventory(rows: Sequence[BoundaryAudit]) -> None:
    """Require the frozen gross-semantic inventory and recheck each metric."""

    _require(all(isinstance(row, BoundaryAudit) for row in rows), "boundary inventory contains a non-audit object")
    observed_roles = tuple(row.role for row in rows)
    _require(
        len(observed_roles) == len(set(observed_roles)),
        "boundary inventory contains duplicate roles",
    )
    missing = sorted(set(EXPECTED_BOUNDARY_AUDIT_ROLES) - set(observed_roles))
    unexpected = sorted(set(observed_roles) - set(EXPECTED_BOUNDARY_AUDIT_ROLES))
    _require(not missing and not unexpected, f"boundary inventory mismatch: missing={missing}, unexpected={unexpected}")
    for row in rows:
        if row.role == "l39_attention_probs_exact_captured_operand_operation_check":
            expected_ordinal, expected_layer, expected_operation = 3720, 39, "SOFT_MAX"
        elif row.role == "final_logits_requested_rows":
            spec = ORDINAL_ROLES["final_logits"]
            expected_ordinal, expected_layer, expected_operation = spec.ordinal, spec.layer, spec.operation
        else:
            spec = ORDINAL_ROLES.get(row.role)
            _require(spec is not None, f"boundary role lacks an ordinal binding: {row.role}")
            expected_ordinal, expected_layer, expected_operation = spec.ordinal, spec.layer, spec.operation
        _require(
            (row.ordinal, row.layer, row.operation)
            == (expected_ordinal, expected_layer, expected_operation),
            f"boundary ordinal/operation binding changed for {row.role}",
        )
        threshold = BOUNDARY_SEMANTIC_SENTINELS[row.role]
        _require(
            row.captured_contract == ArithmeticContract.CAPTURED_EMPIRICAL_BACKEND.value
            and row.replay_contract == ArithmeticContract.CONTINUOUS_FLOAT64.value,
            f"boundary arithmetic contract changed for {row.role}",
        )
        _require(
            row.semantic_sentinel_status == "pass"
            and row.maximum_semantic_sentinel_absolute_error
            == threshold.maximum_absolute_error
            and row.semantic_sentinel_rationale == threshold.rationale,
            f"boundary semantic-sentinel declaration changed for {row.role}",
        )
        # Reconstructing via the single validator catches forged NaN/Inf or a
        # post-construction error mutation before any directory is written.
        semantic_sentinel_boundary_audit(
            role=row.role,
            ordinal=row.ordinal,
            layer=row.layer,
            operation=row.operation,
            comparison=row.comparison,
        )


class ReplayAuditor:
    def __init__(self, capture: AssembledRawCapture, token_position: int) -> None:
        self.capture = capture
        self.token_position = token_position
        self.rows: list[BoundaryAudit] = []

    def captured(self, role: str) -> np.ndarray:
        return self.capture.load_ordinal(
            self.token_position, ORDINAL_ROLES[role].ordinal
        )

    def compare(
        self,
        role: str,
        replayed: object,
        *,
        decoder: Any = ggml_vector,
    ) -> np.ndarray:
        spec = ORDINAL_ROLES[role]
        captured = decoder(self.captured(role), role=role)
        computed = np.asarray(replayed)
        comparison = compare_captured_boundary(
            captured,
            computed,
            replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
        )
        self.rows.append(semantic_sentinel_boundary_audit(
            role=role,
            ordinal=spec.ordinal,
            layer=spec.layer,
            operation=spec.operation,
            comparison=comparison,
        ))
        return captured


@dataclass(frozen=True)
class MoEReplay:
    route: np.ndarray
    continuous_ranked_route: np.ndarray
    route_order_matches: bool
    captured_order_continuous_logits: np.ndarray
    continuous_membership_gap: float
    authenticated_route_weights: np.ndarray
    route_weights: np.ndarray
    router_logits: np.ndarray
    router_probabilities: np.ndarray
    routed_gate: np.ndarray
    routed_up: np.ndarray
    routed_swiglu: np.ndarray
    routed_down: np.ndarray
    routed_aggregate: np.ndarray
    shared_gate: np.ndarray
    shared_up: np.ndarray
    shared_swiglu: np.ndarray
    shared_down: np.ndarray
    shared_gate_scalar: np.ndarray
    shared_gated: np.ndarray
    output: np.ndarray


def _matvec(
    reader: TensorReader,
    tensor_name: str,
    value: object,
    *,
    rows_per_chunk: int,
) -> np.ndarray:
    return np.asarray(
        reader.matvec_chunked(
            tensor_name,
            value,
            rows_per_chunk=rows_per_chunk,
            dtype=np.float64,
        )
    )


def _fixed_route_moe(
    reader: TensorReader,
    *,
    layer: int,
    hidden: np.ndarray,
    route: np.ndarray,
    route_weights: np.ndarray,
    rows_per_chunk: int,
) -> MoEReplay:
    ids = np.asarray(route)
    weights = np.asarray(route_weights, dtype=np.float64)
    _require(ids.ndim == 1 and ids.size == 8, f"layer {layer} route must contain exactly eight experts")
    _require(np.issubdtype(ids.dtype, np.integer), f"layer {layer} route IDs are not integers")
    ids = ids.astype(np.int64)
    _require(len(set(int(value) for value in ids)) == ids.size, f"layer {layer} route contains duplicate experts")
    _require(np.all((0 <= ids) & (ids < 256)), f"layer {layer} route contains an out-of-range expert")
    _require(weights.shape == ids.shape and np.all(np.isfinite(weights)), f"layer {layer} route weights are malformed")
    _require(np.all(weights >= 0.0), f"layer {layer} route contains a negative weight")
    _require(float(np.sum(weights)) > 0.0, f"layer {layer} route weights have zero sum")

    router_logits = _matvec(
        reader, f"blk.{layer}.ffn_gate_inp.weight", hidden,
        rows_per_chunk=rows_per_chunk,
    )
    router_probs = softmax_float64(router_logits)
    expert_ids = np.arange(router_logits.size, dtype=np.int64)
    replay_ranking = np.lexsort((expert_ids, -router_logits))
    replay_route = replay_ranking[: ids.size]
    membership_gap = float(
        router_logits[replay_ranking[ids.size - 1]]
        - router_logits[replay_ranking[ids.size]]
    )
    if membership_gap == 0.0:
        route_ordinal = 3656 if layer == 38 else 3736
        raise UnsupportedOrdinalError(
            route_ordinal,
            f"ffn_moe_topk-{layer}",
            "VIEW",
            "continuous router has an exact tie at the top-k membership boundary",
        )
    captured_set = set(int(value) for value in ids)
    replay_set = set(int(value) for value in replay_route)
    if replay_set != captured_set:
        route_ordinal = 3656 if layer == 38 else 3736
        raise UnsupportedOrdinalError(
            route_ordinal,
            f"ffn_moe_topk-{layer}",
            "VIEW",
            "continuous router top-k set differs from authenticated fixed route: "
            f"captured={ids.tolist()}, replay={replay_route.tolist()}, "
            f"missing={sorted(captured_set - replay_set)}, "
            f"unexpected={sorted(replay_set - captured_set)}, "
            f"replay_topk_logits={router_logits[replay_route].tolist()}, "
            f"replay_membership_gap={membership_gap:.17g}",
        )
    # ARGSORT orders experts by the current logits, but downstream GET_ROWS,
    # MUL_MAT_ID, weights, and the final sum are permutation-equivariant when
    # the selected set is unchanged. Fixed-route replay therefore conditions
    # on exact set membership and uses the captured backend order as the
    # canonical expert axis. This also preserves the captured f32 addition
    # order for boundary comparisons. A real membership change still fails.
    selected = router_probs[ids]
    selected_sum = float(np.sum(selected, dtype=np.float64))
    _require(
        np.isfinite(selected_sum) and selected_sum > 0.0,
        f"layer {layer} replay route-weight sum is invalid",
    )
    computed_route_weights = selected / selected_sum

    gates: list[np.ndarray] = []
    ups: list[np.ndarray] = []
    swiglus: list[np.ndarray] = []
    downs: list[np.ndarray] = []
    aggregate = np.zeros_like(hidden, dtype=np.float64)
    for expert, weight in zip(ids, computed_route_weights):
        gate = np.asarray(reader.expert_matvec_chunked(
            layer, int(expert), "gate", hidden,
            rows_per_chunk=rows_per_chunk, dtype=np.float64,
        ))
        up = np.asarray(reader.expert_matvec_chunked(
            layer, int(expert), "up", hidden,
            rows_per_chunk=rows_per_chunk, dtype=np.float64,
        ))
        swiglu = silu_value(gate) * up
        down = np.asarray(reader.expert_matvec_chunked(
            layer, int(expert), "down", swiglu,
            rows_per_chunk=rows_per_chunk, dtype=np.float64,
        ))
        aggregate += float(weight) * down
        gates.append(gate)
        ups.append(up)
        swiglus.append(swiglu)
        downs.append(down)

    shared_gate = _matvec(
        reader, f"blk.{layer}.ffn_gate_shexp.weight", hidden,
        rows_per_chunk=rows_per_chunk,
    )
    shared_up = _matvec(
        reader, f"blk.{layer}.ffn_up_shexp.weight", hidden,
        rows_per_chunk=rows_per_chunk,
    )
    shared_swiglu = silu_value(shared_gate) * shared_up
    shared_down = _matvec(
        reader, f"blk.{layer}.ffn_down_shexp.weight", shared_swiglu,
        rows_per_chunk=rows_per_chunk,
    )
    shared_router = np.asarray(
        reader.read_vector(f"blk.{layer}.ffn_gate_inp_shexp.weight", dtype=np.float64)
    )
    _require(shared_router.shape == hidden.shape, f"layer {layer} shared-router vector shape differs")
    shared_gate_scalar = sigmoid_float64(np.asarray([shared_router @ hidden]))
    shared_gated = shared_down * float(shared_gate_scalar[0])
    output = aggregate + shared_gated
    return MoEReplay(
        route=ids,
        continuous_ranked_route=replay_route,
        route_order_matches=bool(np.array_equal(replay_route, ids)),
        captured_order_continuous_logits=router_logits[ids].copy(),
        continuous_membership_gap=membership_gap,
        authenticated_route_weights=weights.copy(),
        route_weights=computed_route_weights,
        router_logits=router_logits,
        router_probabilities=router_probs,
        routed_gate=np.stack(gates),
        routed_up=np.stack(ups),
        routed_swiglu=np.stack(swiglus),
        routed_down=np.stack(downs),
        routed_aggregate=aggregate,
        shared_gate=shared_gate,
        shared_up=shared_up,
        shared_swiglu=shared_swiglu,
        shared_down=shared_down,
        shared_gate_scalar=shared_gate_scalar,
        shared_gated=shared_gated,
        output=output,
    )


@dataclass(frozen=True)
class RouteDiagnostic:
    """Durable record of fixed-route membership and expert-axis ordering."""

    layer: int
    captured_route: tuple[int, ...]
    continuous_ranked_route: tuple[int, ...]
    route_set_matches: bool
    route_order_matches: bool
    captured_order_continuous_logits: tuple[float, ...]
    authenticated_captured_route_weights: tuple[float, ...]
    continuous_route_weights: tuple[float, ...]
    membership_gap: float

    @classmethod
    def from_moe(cls, layer: int, replay: MoEReplay) -> "RouteDiagnostic":
        captured = tuple(int(value) for value in replay.route)
        ranked = tuple(int(value) for value in replay.continuous_ranked_route)
        return cls(
            layer=layer,
            captured_route=captured,
            continuous_ranked_route=ranked,
            route_set_matches=set(captured) == set(ranked),
            route_order_matches=replay.route_order_matches,
            captured_order_continuous_logits=tuple(
                float(value) for value in replay.captured_order_continuous_logits
            ),
            authenticated_captured_route_weights=tuple(
                float(value) for value in replay.authenticated_route_weights
            ),
            continuous_route_weights=tuple(float(value) for value in replay.route_weights),
            membership_gap=float(replay.continuous_membership_gap),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "captured_route": list(self.captured_route),
            "continuous_ranked_route": list(self.continuous_ranked_route),
            "route_set_matches": self.route_set_matches,
            "route_order_matches": self.route_order_matches,
            "captured_order_continuous_logits": list(self.captured_order_continuous_logits),
            "authenticated_captured_route_weights": list(
                self.authenticated_captured_route_weights
            ),
            "continuous_route_weights": list(self.continuous_route_weights),
            "membership_gap": self.membership_gap,
        }


def _audit_moe(auditor: ReplayAuditor, *, prefix: str, result: MoEReplay) -> None:
    auditor.compare(f"{prefix}_router_logits", result.router_logits)
    auditor.compare(f"{prefix}_router_probs", result.router_probabilities)
    captured_route = ggml_vector(auditor.captured(f"{prefix}_route"), role=f"{prefix}_route")
    _require(np.array_equal(captured_route.astype(np.int64), result.route), f"{prefix} fixed route changed")
    auditor.compare(f"{prefix}_route_weights", result.route_weights)
    auditor.compare(f"{prefix}_routed_gate", result.routed_gate, decoder=ggml_ne0_ne1_to_rows)
    auditor.compare(f"{prefix}_routed_up", result.routed_up, decoder=ggml_ne0_ne1_to_rows)
    auditor.compare(f"{prefix}_routed_swiglu", result.routed_swiglu, decoder=ggml_ne0_ne1_to_rows)
    auditor.compare(f"{prefix}_routed_down", result.routed_down, decoder=ggml_ne0_ne1_to_rows)
    auditor.compare(f"{prefix}_routed_aggregate", result.routed_aggregate)
    auditor.compare(f"{prefix}_shared_gate", result.shared_gate)
    auditor.compare(f"{prefix}_shared_up", result.shared_up)
    auditor.compare(f"{prefix}_shared_swiglu", result.shared_swiglu)
    auditor.compare(f"{prefix}_shared_down", result.shared_down)
    auditor.compare(f"{prefix}_shared_gate_scalar", result.shared_gate_scalar)
    auditor.compare(f"{prefix}_shared_gated", result.shared_gated)
    auditor.compare(f"{prefix}_moe_output", result.output)


def _derive_text_imrope(
    *,
    metadata: ArithmeticMetadata,
    position_payload: np.ndarray,
    absolute_position: int,
    source_sha256: str,
) -> AuthenticatedRoPEInputs:
    """Derive pinned llama.cpp NEOX text-IMRoPE factors.

    The sidecar authenticates ``[text,text,text,0]``.  Equal text coordinates
    collapse the first three IMRoPE sections to ordinary NEOX RoPE over the
    64 rotary dimensions.  Pair ``i`` is ``(i, i + n_rot/2)`` and its inverse
    frequency is ``base ** (-2*i/n_rot)``.  Both Q and K post-RoPE captures are
    audited immediately; a wrong kernel convention therefore fails at the
    first ROPE ordinal instead of being selected from captured values.
    """

    position = np.asarray(position_payload)
    _require(position.dtype == np.dtype("<i4") or position.dtype == np.dtype(np.int32), "ROPE sidecar must be exact i32")
    flat = position.reshape(-1).astype(np.int64)
    _require(
        np.array_equal(flat, np.asarray([absolute_position] * 3 + [0], dtype=np.int64)),
        "ROPE sidecar is not the pinned text-only IMRoPE position vector",
    )
    pair_count = metadata.rope_dimension_count // 2
    pair_indices = np.stack(
        (np.arange(pair_count, dtype=np.int64), np.arange(pair_count, dtype=np.int64) + pair_count),
        axis=1,
    )
    inverse_frequency = metadata.rope_frequency_base ** (
        -2.0 * np.arange(pair_count, dtype=np.float64) / metadata.rope_dimension_count
    )
    angle = float(absolute_position) * inverse_frequency
    contract_source = _canonical_sha256(
        {
            "schema": "rankbounds-pinned-qwen35-text-imrope-v1",
            "position_payload_sha256": source_sha256,
            "position_content_sha256": replay_array_content_sha256(position),
            "absolute_position": absolute_position,
            "dimension_count": metadata.rope_dimension_count,
            "sections": list(metadata.rope_dimension_sections),
            "frequency_base": metadata.rope_frequency_base,
            "pairing": "neox_half_split",
            "llama_cpp_commit": EXPECTED_LLAMA_CPP_COMMIT,
        }
    )
    return AuthenticatedRoPEInputs(
        absolute_position=absolute_position,
        position_input=position,
        cache_position_coordinate=0,
        position_input_content_sha256=replay_array_content_sha256(position),
        pair_indices=pair_indices,
        cosine=np.cos(angle),
        sine=np.sin(angle),
        source_sha256=contract_source,
    )


def _attention_sidecar_contracts(
    capture: AssembledRawCapture,
    token_position: int,
    *,
    metadata: ArithmeticMetadata,
    key_cache: np.ndarray,
) -> tuple[AuthenticatedRoPEInputs, AuthenticatedAttentionContext, AuthenticatedAttentionMask]:
    absolute_position = capture.require_ordinal(token_position, 3699).absolute_position
    rope_item = capture.require_replay_input(token_position, "rope_position_input")
    context_item = capture.require_replay_input(token_position, "context_length")
    key_indices_item = capture.require_replay_input(token_position, "k_cache_write_indices")
    value_indices_item = capture.require_replay_input(token_position, "v_cache_write_indices")
    mask_item = capture.require_replay_input(token_position, "attention_kq_mask")
    rope_payload = rope_item.load()
    context_payload = context_item.load()
    key_indices = key_indices_item.load()
    value_indices = value_indices_item.load()
    mask_payload = mask_item.load()
    context_length = int(context_payload.reshape(-1)[0])
    write_index = int(key_indices.reshape(-1)[0])
    flattened_value_indices = value_indices.reshape(-1).astype(np.int64)
    _require(flattened_value_indices.size == metadata.kv_heads * metadata.attention_head_width, "V-cache index sidecar has the wrong feature count")
    if flattened_value_indices.size > 1:
        differences = np.diff(flattened_value_indices)
        _require(np.all(differences == differences[0]) and int(differences[0]) > 0, "V-cache indices do not expose one storage stride")
        storage_capacity = int(differences[0])
    else:
        raise GenuineReplayError("V-cache index sidecar cannot authenticate storage capacity")
    _require(np.all(flattened_value_indices % storage_capacity == write_index), "V-cache indices disagree with K write index")
    mask = ggml_vector(mask_payload, role="attention_kq_mask")
    finite = np.flatnonzero(np.isfinite(mask))
    _require(finite.size == context_length, "attention mask finite count differs from authenticated context length")
    active_indices = tuple(int(value) for value in finite)
    source = _canonical_sha256(
        {
            "schema": "rankbounds-attention-context-composite-v1",
            "context": context_item.payload_sha256,
            "key_indices": key_indices_item.payload_sha256,
            "value_indices": value_indices_item.payload_sha256,
            "mask": mask_item.payload_sha256,
        }
    )
    context = AuthenticatedAttentionContext(
        absolute_position=absolute_position,
        context_length=context_length,
        cache_capacity=int(key_cache.shape[1]),
        storage_cache_capacity=storage_capacity,
        write_index=write_index,
        active_cache_indices=active_indices,
        context_length_input=context_payload,
        context_length_input_content_sha256=replay_array_content_sha256(context_payload),
        key_cache_write_indices=key_indices,
        key_cache_write_indices_content_sha256=replay_array_content_sha256(key_indices),
        value_cache_write_indices=value_indices,
        value_cache_write_indices_content_sha256=replay_array_content_sha256(value_indices),
        source_sha256=source,
    )
    mask_contract = AuthenticatedAttentionMask(
        absolute_position=absolute_position,
        values=mask,
        values_content_sha256=replay_array_content_sha256(mask),
        source_sha256=mask_item.payload_sha256,
    )
    rope_contract = _derive_text_imrope(
        metadata=metadata,
        position_payload=rope_payload,
        absolute_position=absolute_position,
        source_sha256=rope_item.payload_sha256,
    )
    return rope_contract, context, mask_contract


_MODEL_BINDING_SEAL = object()
_RESULT_SEAL = object()


@dataclass(frozen=True)
class AuthenticatedModelBinding:
    path: Path
    file_size: int
    sha256: str
    stat_device: int
    stat_inode: int
    stat_mtime_ns: int
    _seal: object


def authenticate_model_reader(reader: ReadOnlyGGUFTensorReader) -> AuthenticatedModelBinding:
    """Hash and bind the concrete read-only reader before scientific use."""

    _require(
        isinstance(reader, ReadOnlyGGUFTensorReader),
        "genuine replay requires the concrete bounded read-only GGUF reader",
    )
    path = Path(reader.index.path).resolve(strict=True)
    stat_result = path.stat()
    _require(stat_result.st_size == EXPECTED_MODEL_BYTES, "authoritative GGUF size differs")
    observed_sha256 = _sha256_file(path)
    _require(observed_sha256 == EXPECTED_MODEL_SHA256, "authoritative GGUF SHA-256 differs")
    return AuthenticatedModelBinding(
        path=path,
        file_size=stat_result.st_size,
        sha256=observed_sha256,
        stat_device=int(stat_result.st_dev),
        stat_inode=int(stat_result.st_ino),
        stat_mtime_ns=int(stat_result.st_mtime_ns),
        _seal=_MODEL_BINDING_SEAL,
    )


def _validate_model_binding(
    reader: TensorReader, binding: AuthenticatedModelBinding
) -> None:
    _require(
        isinstance(binding, AuthenticatedModelBinding)
        and binding._seal is _MODEL_BINDING_SEAL,
        "model binding was not created by authenticate_model_reader",
    )
    reader_path = Path(reader.index.path).resolve(strict=True)
    _require(reader_path == binding.path, "authenticated model binding belongs to a different reader path")
    current = reader_path.stat()
    _require(
        current.st_size == binding.file_size
        and int(current.st_dev) == binding.stat_device
        and int(current.st_ino) == binding.stat_inode
        and int(current.st_mtime_ns) == binding.stat_mtime_ns,
        "authoritative GGUF identity/stat metadata changed after authentication",
    )
    _require(binding.sha256 == EXPECTED_MODEL_SHA256, "model binding SHA-256 is not authoritative")


@dataclass(frozen=True)
class GenuineReplayResult:
    schema: str
    status: str
    scientific_use_authorized: bool
    input_authentication_passed: bool
    semantic_sentinel_passed: bool
    gate_a_replay_agreement_passed: bool
    complete_final_logits: bool
    model_reverified_after_replay: bool
    evidence_grade: str
    token_position: int
    model_sha256: str
    manifest_sha256: str
    graph_sha256: str
    capture_map_sha256: str
    llama_cpp_commit: str
    arithmetic_metadata: ArithmeticMetadata
    requested_output_rows: tuple[int, ...]
    replayed_logits: tuple[float, ...]
    captured_logits: tuple[float, ...]
    route_diagnostics: tuple[RouteDiagnostic, ...]
    boundary_audits: tuple[BoundaryAudit, ...]
    _seal: object

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "scientific_use_authorized": self.scientific_use_authorized,
            "input_authentication_passed": self.input_authentication_passed,
            "semantic_sentinel_passed": self.semantic_sentinel_passed,
            "gate_a_replay_agreement_passed": self.gate_a_replay_agreement_passed,
            "complete_final_logits": self.complete_final_logits,
            "model_reverified_after_replay": self.model_reverified_after_replay,
            "evidence_grade": self.evidence_grade,
            "token_position": self.token_position,
            "model_sha256": self.model_sha256,
            "manifest_sha256": self.manifest_sha256,
            "graph_sha256": self.graph_sha256,
            "capture_map_sha256": self.capture_map_sha256,
            "llama_cpp_commit": self.llama_cpp_commit,
            "arithmetic_metadata": asdict(self.arithmetic_metadata),
            "requested_output_rows": list(self.requested_output_rows),
            "replayed_logits": list(self.replayed_logits),
            "captured_logits": list(self.captured_logits),
            "route_diagnostics": [row.to_mapping() for row in self.route_diagnostics],
            "boundary_audits": [row.to_mapping() for row in self.boundary_audits],
            "scale_aware_boundary_telemetry_contract": {
                "schema": SCALE_AWARE_TELEMETRY_SCHEMA,
                "comparison_schema": BOUNDARY_COMPARISON_SCHEMA,
                "captured_absolute_max": "max(abs(captured))",
                "replayed_absolute_max": "max(abs(replayed))",
                "captured_l2_norm": "stable_l2(captured)",
                "replayed_l2_norm": "stable_l2(replayed)",
                "error_l2_norm": "stable_l2(replayed - captured)",
                "error_root_mean_square": "error_l2_norm / sqrt(element_count)",
                "normalized_root_mean_square_error": (
                    "error_root_mean_square / max(1, captured_root_mean_square)"
                ),
                "relative_l2_error": (
                    "error_l2_norm / captured_l2_norm; null with "
                    "relative_l2_error_defined=false exactly when captured_l2_norm is zero"
                ),
                "max_error_over_max_one_captured_absolute_max": (
                    "absolute_error_max / max(1, captured_absolute_max)"
                ),
                "gate_a_threshold_selected": False,
                "used_for_gate_a": False,
            },
            "evidence_boundary": (
                "genuine authenticated inputs; continuous float64 replay compared "
                "with empirical backend float32; observed errors are not universal bounds"
            ),
        }


def finalize_model_reverification(
    result: GenuineReplayResult,
    reader: TensorReader,
    binding: AuthenticatedModelBinding,
) -> GenuineReplayResult:
    """Close the model-path TOCTOU window before any result is writable."""

    _validate_model_binding(reader, binding)
    observed_sha = _sha256_file(binding.path)
    _require(observed_sha == binding.sha256, "authoritative GGUF SHA-256 changed during replay")
    current = binding.path.stat()
    _require(
        current.st_size == binding.file_size
        and int(current.st_dev) == binding.stat_device
        and int(current.st_ino) == binding.stat_inode
        and int(current.st_mtime_ns) == binding.stat_mtime_ns,
        "authoritative GGUF stat identity changed during completion hash",
    )
    # This implementation has only gross semantic sentinels. A separate,
    # independently frozen scale-aware Gate-A agreement policy does not yet
    # exist, so neither a sampled nor a full-head replay may authorize science.
    authorized = False
    return replace(
        result,
        scientific_use_authorized=authorized,
        gate_a_replay_agreement_passed=False,
        model_reverified_after_replay=True,
        _seal=_RESULT_SEAL,
    )


def _requested_rows(rows: Iterable[int], vocabulary_rows: int) -> tuple[int, ...]:
    result = tuple(int(row) for row in rows)
    _require(bool(result), "at least one output-head row must be requested explicitly")
    _require(len(set(result)) == len(result), "requested output-head rows contain duplicates")
    _require(all(0 <= row < vocabulary_rows for row in result), "requested output-head row is outside the vocabulary")
    return result


def replay_requested_output_rows(
    reader: TensorReader,
    normalized_hidden: object,
    rows: Sequence[int],
    *,
    rows_per_chunk: int,
) -> tuple[float, ...]:
    """Evaluate only requested output rows, coalescing consecutive chunks."""

    hidden = np.asarray(normalized_hidden, dtype=np.float64)
    _require(hidden.ndim == 1 and np.all(np.isfinite(hidden)), "normalized final hidden is malformed")
    _require(rows_per_chunk > 0, "output-head rows_per_chunk must be positive")
    indexed = sorted(enumerate(rows), key=lambda item: item[1])
    values = np.empty(len(rows), dtype=np.float64)
    cursor = 0
    while cursor < len(indexed):
        start = indexed[cursor][1]
        stop_cursor = cursor + 1
        while (
            stop_cursor < len(indexed)
            and indexed[stop_cursor][1] == indexed[stop_cursor - 1][1] + 1
            and stop_cursor - cursor < rows_per_chunk
        ):
            stop_cursor += 1
        stop = indexed[stop_cursor - 1][1] + 1
        weight_rows = reader.read_rows(
            "output.weight", start, stop, dtype=np.float64
        )
        _require(
            weight_rows.shape == (stop - start, hidden.size),
            "output-head row chunk has the wrong shape",
        )
        chunk_logits = weight_rows @ hidden
        for original_index, row in indexed[cursor:stop_cursor]:
            values[original_index] = chunk_logits[row - start]
        cursor = stop_cursor
    _require(np.all(np.isfinite(values)), "requested output-head logits are nonfinite")
    return tuple(float(value) for value in values)


def _apply_rope_contract(value: np.ndarray, contract: AuthenticatedRoPEInputs) -> np.ndarray:
    # Use the public authenticated primitive indirectly through its exact
    # arrays to keep this module's graph logic explicit.
    from_module = None
    try:
        from .two_layer_replay import apply_authenticated_rope_inputs_float64 as from_module
    except (ImportError, ValueError):
        from two_layer_replay import apply_authenticated_rope_inputs_float64 as from_module  # type: ignore
    return from_module(value, contract, expected_absolute_position=contract.absolute_position)


def replay_authenticated_suffix(
    capture: AssembledRawCapture,
    reader: TensorReader,
    *,
    token_position: int,
    requested_output_rows: Iterable[int],
    rows_per_chunk: int = 128,
    model_binding: AuthenticatedModelBinding,
) -> GenuineReplayResult:
    """Replay one genuine token without exact-activation resets between layers."""

    _require(isinstance(capture, AssembledRawCapture), "replay requires AssembledRawCapture")
    _require(capture.replay_readiness == "ready", f"capture replay is blocked: {capture.replay_block_reason}")
    _require(not capture.missing_replay_inputs, f"capture is missing replay inputs: {capture.missing_replay_inputs}")
    _require(token_position in capture.token_positions, "requested token is absent from capture")
    _require(rows_per_chunk > 0, "rows_per_chunk must be positive")
    _validate_model_binding(reader, model_binding)
    authenticate_ordinal_roles(capture, token_position)
    metadata = authenticate_arithmetic_metadata(reader.index)
    rows = _requested_rows(requested_output_rows, metadata.vocabulary_rows)
    auditor = ReplayAuditor(capture, token_position)

    # Layer 38: complete GDN block from the exact suffix entrance.
    l38_input = ggml_vector(auditor.captured("suffix_entrance"), role="suffix_entrance").astype(np.float64)
    l38_attn_norm = rmsnorm_float64(
        l38_input,
        reader.read_vector("blk.38.attn_norm.weight", dtype=np.float64),
        epsilon=metadata.rms_epsilon,
    )
    auditor.compare("l38_attn_norm", l38_attn_norm)
    qkv = _matvec(reader, "blk.38.attn_qkv.weight", l38_attn_norm, rows_per_chunk=rows_per_chunk)
    auditor.compare("l38_qkv_projection", qkv)
    history_raw = _squeeze_ggml(auditor.captured("l38_conv_history"), role="l38_conv_history")
    _require(history_raw.shape == (3, 8192), "layer-38 convolution history axes differ from observed graph")
    convolution_input = np.concatenate((history_raw.astype(np.float64), qkv[None, :]), axis=0)
    kernel_descriptor = reader.index.tensor("blk.38.ssm_conv1d.weight")
    kernel = reader.read_rows(
        kernel_descriptor.name, 0, kernel_descriptor.dimensions[1], dtype=np.float64
    )
    convolution_raw = depthwise_causal_conv1d_float64(convolution_input, kernel)
    auditor.compare("l38_conv_raw", convolution_raw.reshape(-1))
    alpha = _matvec(reader, "blk.38.ssm_alpha.weight", l38_attn_norm, rows_per_chunk=rows_per_chunk)[None, :]
    beta = _matvec(reader, "blk.38.ssm_beta.weight", l38_attn_norm, rows_per_chunk=rows_per_chunk)[None, :]
    prepared_gdn = prepare_gated_delta_inputs_float64(
        convolution_raw,
        alpha,
        beta,
        reader.read_vector("blk.38.ssm_dt.bias", dtype=np.float64),
        reader.read_vector("blk.38.ssm_a", dtype=np.float64),
        key_heads=metadata.gdn_key_heads,
        value_heads=metadata.gdn_value_heads,
        head_width=metadata.gdn_head_width,
        l2_epsilon=metadata.gdn_l2_epsilon,
    )
    auditor.compare("l38_query", prepared_gdn.query[0], decoder=ggml_heads)
    auditor.compare("l38_key", prepared_gdn.key[0], decoder=ggml_heads)
    auditor.compare("l38_value", prepared_gdn.value[0], decoder=ggml_heads)
    auditor.compare("l38_log_decay", prepared_gdn.log_decay.reshape(-1))
    auditor.compare(
        "l38_beta",
        prepared_gdn.beta.reshape(-1),
        decoder=ggml_ne1_singleton_vector,
    )
    state_before_captured = ggml_gdn_state(auditor.captured("l38_state_before"), role="l38_state_before")
    gdn = gated_delta_net_float64(
        prepared_gdn.query,
        prepared_gdn.key,
        prepared_gdn.value,
        prepared_gdn.log_decay,
        prepared_gdn.beta,
        gdn_captured_state_to_logical_float64(state_before_captured),
        snapshot_count=1,
    )
    auditor.compare("l38_gdn_output", gdn.output[0], decoder=ggml_heads)
    auditor.compare(
        "l38_state_after",
        gdn_logical_state_to_captured_float64(gdn.final_state),
        decoder=ggml_gdn_state,
    )
    z = _matvec(reader, "blk.38.attn_gate.weight", l38_attn_norm, rows_per_chunk=rows_per_chunk)
    auditor.compare("l38_z", z)
    post_gdn = gated_delta_postprocess_float64(
        gdn.output,
        z.reshape(1, metadata.gdn_value_heads, metadata.gdn_head_width),
        reader.read_vector("blk.38.ssm_norm.weight", dtype=np.float64),
        reader.read_rows("blk.38.ssm_out.weight", 0, 2048, dtype=np.float64),
        epsilon=metadata.rms_epsilon,
    )
    auditor.compare("l38_gdn_norm", post_gdn.normalized[0], decoder=ggml_heads)
    auditor.compare("l38_gdn_gated", post_gdn.gated[0], decoder=ggml_heads)
    l38_attention_output = post_gdn.projected[0]
    auditor.compare("l38_attention_output", l38_attention_output)
    l38_residual = residual_add_float64(l38_input, l38_attention_output)
    auditor.compare("l38_attention_residual", l38_residual)
    l38_moe_input = rmsnorm_float64(
        l38_residual,
        reader.read_vector("blk.38.post_attention_norm.weight", dtype=np.float64),
        epsilon=metadata.rms_epsilon,
    )
    auditor.compare("l38_moe_input", l38_moe_input)
    l38_route = ggml_vector(auditor.captured("l38_route"), role="l38_route")
    l38_route_weights = ggml_vector(auditor.captured("l38_route_weights"), role="l38_route_weights").astype(np.float64)
    l38_moe = _fixed_route_moe(
        reader, layer=38, hidden=l38_moe_input,
        route=l38_route, route_weights=l38_route_weights,
        rows_per_chunk=rows_per_chunk,
    )
    _audit_moe(auditor, prefix="l38", result=l38_moe)
    l38_output = residual_add_float64(l38_residual, l38_moe.output)
    auditor.compare("l38_output", l38_output)

    # Layer 39 full attention.  The pinned qwen35moe graph emits one
    # [Q-width, gate-width] pair per query head.
    l39_attn_norm = rmsnorm_float64(
        l38_output,
        reader.read_vector("blk.39.attn_norm.weight", dtype=np.float64),
        epsilon=metadata.rms_epsilon,
    )
    auditor.compare("l39_attn_norm", l39_attn_norm)
    joint = _matvec(reader, "blk.39.attn_q.weight", l39_attn_norm, rows_per_chunk=rows_per_chunk)
    auditor.compare("l39_joint_q_gate", joint)
    q_heads, query_gate = split_layer39_joint_q_gate(
        joint,
        query_heads=metadata.query_heads,
        head_width=metadata.attention_head_width,
    )
    q_pre = rmsnorm_float64(
        q_heads,
        reader.read_vector("blk.39.attn_q_norm.weight", dtype=np.float64),
        epsilon=metadata.rms_epsilon,
        axis=-1,
    )
    captured_q_pre = auditor.compare("l39_query_pre_rope", q_pre, decoder=ggml_heads)
    value_flat = _matvec(reader, "blk.39.attn_v.weight", l39_attn_norm, rows_per_chunk=rows_per_chunk)
    key_flat = _matvec(reader, "blk.39.attn_k.weight", l39_attn_norm, rows_per_chunk=rows_per_chunk)
    captured_value_flat = auditor.compare("l39_value", value_flat)
    auditor.compare("l39_key", key_flat)
    k_pre = rmsnorm_float64(
        key_flat.reshape(metadata.kv_heads, metadata.attention_head_width),
        reader.read_vector("blk.39.attn_k_norm.weight", dtype=np.float64),
        epsilon=metadata.rms_epsilon,
        axis=-1,
    )
    captured_k_pre = auditor.compare("l39_key_pre_rope", k_pre, decoder=ggml_heads)
    key_cache_record = capture.require_ordinal(
        token_position, ORDINAL_ROLES["l39_key_cache_after"].ordinal
    )
    value_cache_record = capture.require_ordinal(
        token_position, ORDINAL_ROLES["l39_value_cache_after"].ordinal
    )
    key_cache = ggml_layer39_key_cache(
        key_cache_record.load(),
        role="l39_key_cache_after",
        byte_strides=key_cache_record.byte_strides,
    )
    value_cache = ggml_layer39_value_cache(
        value_cache_record.load(),
        role="l39_value_cache_after",
        byte_strides=value_cache_record.byte_strides,
    )
    rope_contract, attention_context, attention_mask = _attention_sidecar_contracts(
        capture, token_position, metadata=metadata, key_cache=key_cache
    )
    q_post = _apply_rope_contract(q_pre, rope_contract)
    k_post = _apply_rope_contract(k_pre, rope_contract)
    # These two audits authenticate the pinned IMRoPE formula before it may be
    # used by attention.  There is no exact captured-activation reset here.
    captured_q_post = ggml_heads(
        auditor.captured("l39_query_post_rope"), role="l39_query_post_rope"
    )
    captured_k_post = ggml_heads(
        auditor.captured("l39_key_post_rope"), role="l39_key_post_rope"
    )
    verify_observed_rope_semantics(
        captured_q_pre,
        captured_q_post,
        rope_contract,
        ordinal=ORDINAL_ROLES["l39_query_post_rope"].ordinal,
        name=ORDINAL_ROLES["l39_query_post_rope"].name,
    )
    verify_observed_rope_semantics(
        captured_k_pre,
        captured_k_post,
        rope_contract,
        ordinal=ORDINAL_ROLES["l39_key_post_rope"].ordinal,
        name=ORDINAL_ROLES["l39_key_post_rope"].name,
    )
    auditor.compare("l39_query_post_rope", q_post, decoder=ggml_heads)
    auditor.compare("l39_key_post_rope", k_post, decoder=ggml_heads)

    # Independently authenticate that the captured post-SET_ROWS cache views
    # contain the captured current K/V. The probabilities from this call are
    # intentionally ignored: recomputing QK here would conflate the MUL_MAT
    # accumulation contract with ordinal 3720's SOFT_MAX operation.
    full_attention_post_update_kv_float64(
        captured_q_post,
        captured_k_post,
        captured_value_flat.reshape(metadata.kv_heads, metadata.attention_head_width),
        key_cache,
        value_cache,
        context=attention_context,
        scale=metadata.attention_scale,
        additive_mask=attention_mask,
        query_gate=None,
        output_weight=None,
    )

    # Reproduce SET_ROWS on the propagated path. Only the authenticated write
    # row is replaced; every prior cache row remains the captured suffix input.
    continuous_key_cache = key_cache.copy()
    continuous_value_cache = value_cache.copy()
    continuous_key_cache[:, attention_context.write_index, :] = k_post.astype(
        continuous_key_cache.dtype
    )
    continuous_value_cache[:, attention_context.write_index, :] = value_flat.reshape(
        metadata.kv_heads, metadata.attention_head_width
    ).astype(continuous_value_cache.dtype)

    # Record continuous QK accumulation separately at its genuine ordinal.
    # This comparison includes propagated Q/K differences and the float64
    # matmul contract, but it is not used as an exact SOFT_MAX operand.
    continuous_scores = attention_qk_scores_float64(q_post, continuous_key_cache)
    captured_scores = auditor.compare(
        "l39_attention_scores", continuous_scores, decoder=ggml_attention_scores
    )

    # Identify SOFT_MAX_EXT using the exact authenticated ordinal-3719 operand,
    # scale, and mask. This reset is diagnostic only; the propagated attention
    # below continues to recompute QK from q_post and continuous_key_cache.
    captured_probabilities = ggml_attention_probabilities(
        auditor.captured("l39_attention_probs"), role="l39_attention_probs"
    )
    exact_operand_probabilities = softmax_ext_from_exact_operand_float64(
        captured_scores,
        attention_mask.values,
        scale=metadata.attention_scale,
    )
    operation_comparison = compare_captured_boundary(
        captured_probabilities,
        exact_operand_probabilities,
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )
    auditor.rows.append(semantic_sentinel_boundary_audit(
        role="l39_attention_probs_exact_captured_operand_operation_check",
        ordinal=3720,
        layer=39,
        operation="SOFT_MAX",
        comparison=operation_comparison,
    ))
    attention = full_attention_post_update_kv_float64(
        q_post,
        k_post,
        value_flat.reshape(metadata.kv_heads, metadata.attention_head_width),
        continuous_key_cache,
        continuous_value_cache,
        context=attention_context,
        scale=metadata.attention_scale,
        additive_mask=attention_mask,
        query_gate=query_gate,
        output_weight=reader.read_rows("blk.39.attn_output.weight", 0, 2048, dtype=np.float64),
    )
    auditor.compare("l39_attention_probs", attention.probabilities, decoder=ggml_attention_probabilities)
    auditor.compare("l39_attention_pregate", attention.pregate_heads.reshape(-1))
    auditor.compare("l39_gate_sigmoid", sigmoid_float64(query_gate).reshape(-1))
    auditor.compare("l39_attention_gated", attention.gated_heads.reshape(-1))
    _require(attention.projected_output is not None, "layer-39 attention projection was not evaluated")
    l39_attention_output = attention.projected_output
    auditor.compare("l39_attention_output", l39_attention_output)
    l39_residual = residual_add_float64(l38_output, l39_attention_output)
    auditor.compare("l39_attention_residual", l39_residual)
    l39_moe_input = rmsnorm_float64(
        l39_residual,
        reader.read_vector("blk.39.post_attention_norm.weight", dtype=np.float64),
        epsilon=metadata.rms_epsilon,
    )
    auditor.compare("l39_moe_input", l39_moe_input)
    l39_route = ggml_vector(auditor.captured("l39_route"), role="l39_route")
    l39_route_weights = ggml_vector(auditor.captured("l39_route_weights"), role="l39_route_weights").astype(np.float64)
    l39_moe = _fixed_route_moe(
        reader, layer=39, hidden=l39_moe_input,
        route=l39_route, route_weights=l39_route_weights,
        rows_per_chunk=rows_per_chunk,
    )
    _audit_moe(auditor, prefix="l39", result=l39_moe)
    final_hidden = residual_add_float64(l39_residual, l39_moe.output)
    auditor.compare("final_hidden", final_hidden)
    final_normalized = rmsnorm_float64(
        final_hidden,
        reader.read_vector("output_norm.weight", dtype=np.float64),
        epsilon=metadata.rms_epsilon,
    )
    auditor.compare("final_normalized", final_normalized)

    captured_all_logits = ggml_vector(auditor.captured("final_logits"), role="final_logits")
    replayed_logits = list(
        replay_requested_output_rows(
            reader, final_normalized, rows, rows_per_chunk=rows_per_chunk
        )
    )
    captured_logits = [float(captured_all_logits[row]) for row in rows]
    comparison = compare_captured_boundary(
        np.asarray(captured_logits, dtype=np.float32),
        np.asarray(replayed_logits, dtype=np.float64),
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )
    spec = ORDINAL_ROLES["final_logits"]
    auditor.rows.append(semantic_sentinel_boundary_audit(
        role="final_logits_requested_rows",
        ordinal=spec.ordinal,
        layer=None,
        operation=spec.operation,
        comparison=comparison,
    ))
    validate_semantic_sentinel_inventory(auditor.rows)
    complete_final_logits = len(rows) == metadata.vocabulary_rows and all(
        row == index for index, row in enumerate(rows)
    )
    manifest_selection = capture.manifest.get("capture_selection")
    _require(isinstance(manifest_selection, Mapping), "capture selection metadata is missing")
    return GenuineReplayResult(
        schema=REPLAY_SCHEMA,
        status=(
            "full_output_head_semantic_diagnostic"
            if complete_final_logits
            else "partial_output_head_semantic_diagnostic"
        ),
        scientific_use_authorized=False,
        input_authentication_passed=True,
        semantic_sentinel_passed=True,
        gate_a_replay_agreement_passed=False,
        complete_final_logits=complete_final_logits,
        model_reverified_after_replay=False,
        evidence_grade=EVIDENCE_GRADE,
        token_position=token_position,
        model_sha256=model_binding.sha256,
        manifest_sha256=capture.manifest_sha256,
        graph_sha256=str(manifest_selection.get("graph_sha256")),
        capture_map_sha256=str(manifest_selection.get("capture_map_sha256")),
        llama_cpp_commit=str(capture.manifest.get("llama_cpp_commit")),
        arithmetic_metadata=metadata,
        requested_output_rows=rows,
        replayed_logits=tuple(replayed_logits),
        captured_logits=tuple(captured_logits),
        route_diagnostics=(
            RouteDiagnostic.from_moe(38, l38_moe),
            RouteDiagnostic.from_moe(39, l39_moe),
        ),
        boundary_audits=tuple(auditor.rows),
        _seal=_RESULT_SEAL,
    )


def validate_genuine_result(result: GenuineReplayResult) -> None:
    """Revalidate a sealed result before any complete or partial output."""

    _require(isinstance(result, GenuineReplayResult), "result writer requires GenuineReplayResult")
    _require(result._seal is _RESULT_SEAL, "result was not constructed by the genuine replay module")
    _require(result.schema == REPLAY_SCHEMA, "result schema differs")
    _require(result.evidence_grade == EVIDENCE_GRADE, "result evidence label differs")
    _require(result.model_sha256 == EXPECTED_MODEL_SHA256, "result model SHA-256 differs")
    _require(result.graph_sha256 == EXPECTED_GRAPH_SHA256, "result graph SHA-256 differs")
    _require(result.capture_map_sha256 == EXPECTED_CAPTURE_MAP_SHA256, "result TSV capture-map SHA-256 differs")
    _require(result.llama_cpp_commit == EXPECTED_LLAMA_CPP_COMMIT, "result llama.cpp commit differs")
    _hex_sha256(result.manifest_sha256, "result manifest_sha256")
    _require(
        result.input_authentication_passed is True
        and result.semantic_sentinel_passed is True
        and result.model_reverified_after_replay is True,
        "controlled, unauthenticated, gross-semantically invalid, or non-reverified replay cannot be written",
    )
    _require(
        result.gate_a_replay_agreement_passed is False
        and result.scientific_use_authorized is False,
        "sentinel-only replay cannot pass Gate A or authorize scientific use",
    )
    validate_semantic_sentinel_inventory(result.boundary_audits)
    metadata = result.arithmetic_metadata
    _require(
        metadata.architecture == "qwen35moe"
        and metadata.hidden_width == 2048
        and metadata.vocabulary_rows == 248_320,
        "result arithmetic geometry differs from the authenticated model",
    )
    rows = _requested_rows(result.requested_output_rows, metadata.vocabulary_rows)
    _require(
        len(result.replayed_logits) == len(rows)
        and len(result.captured_logits) == len(rows),
        "result output-row/logit lengths differ",
    )
    _require(
        np.all(np.isfinite(np.asarray(result.replayed_logits, dtype=np.float64)))
        and np.all(np.isfinite(np.asarray(result.captured_logits, dtype=np.float64))),
        "result logits contain NaN or infinity",
    )
    _require(
        tuple(item.layer for item in result.route_diagnostics) == (38, 39),
        "result route diagnostics must cover layers 38 and 39 exactly once",
    )
    for item in result.route_diagnostics:
        captured_route = tuple(int(value) for value in item.captured_route)
        continuous_route = tuple(int(value) for value in item.continuous_ranked_route)
        _require(
            len(captured_route) == len(continuous_route) == 8
            and len(set(captured_route)) == len(set(continuous_route)) == 8
            and all(0 <= value < 256 for value in (*captured_route, *continuous_route)),
            f"layer {item.layer} route diagnostic is malformed",
        )
        set_matches = set(captured_route) == set(continuous_route)
        order_matches = captured_route == continuous_route
        _require(
            item.route_set_matches is set_matches and set_matches,
            f"layer {item.layer} route diagnostic does not preserve fixed-route membership",
        )
        _require(
            item.route_order_matches is order_matches,
            f"layer {item.layer} route-order diagnostic is inconsistent",
        )
        _require(
            len(item.captured_order_continuous_logits) == 8
            and len(item.authenticated_captured_route_weights) == 8
            and len(item.continuous_route_weights) == 8,
            f"layer {item.layer} route diagnostic vector length differs",
        )
        diagnostic_values = np.asarray(
            (
                *item.captured_order_continuous_logits,
                *item.authenticated_captured_route_weights,
                *item.continuous_route_weights,
                item.membership_gap,
            ),
            dtype=np.float64,
        )
        _require(
            bool(np.all(np.isfinite(diagnostic_values))) and item.membership_gap > 0.0,
            f"layer {item.layer} route diagnostic contains invalid numeric values",
        )
        _require(
            all(value >= 0.0 for value in item.authenticated_captured_route_weights)
            and all(value >= 0.0 for value in item.continuous_route_weights)
            and sum(item.authenticated_captured_route_weights) > 0.0
            and np.isclose(sum(item.continuous_route_weights), 1.0, rtol=0.0, atol=1e-12),
            f"layer {item.layer} route-weight diagnostic is invalid",
        )
    full_head = len(rows) == metadata.vocabulary_rows and all(
        row == index for index, row in enumerate(rows)
    )
    _require(result.complete_final_logits is full_head, "result full-output-head declaration differs from row coverage")
    expected_status = (
        "full_output_head_semantic_diagnostic"
        if full_head
        else "partial_output_head_semantic_diagnostic"
    )
    _require(
        result.status == expected_status,
        "result diagnostic status differs from output-head coverage",
    )


def _write_result_tree(result: GenuineReplayResult, output: Path) -> None:
    """Populate a private staging directory; caller performs atomic publish."""

    (output / "tables").mkdir(parents=True)
    (output / "plots").mkdir()
    (output / "checkpoints").mkdir()
    (output / "logs").mkdir()
    (output / "failures").mkdir()
    mapping = result.to_mapping()
    controlled_metrics = controlled_float32_float64_operation_metrics()
    mapping["controlled_float32_float64_operation_metrics"] = [
        item.to_mapping() for item in controlled_metrics
    ]
    (output / "summary.json").write_text(
        json.dumps(mapping, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    rows = [item.to_mapping() for item in result.boundary_audits]
    fieldnames = list(rows[0])
    with (output / "tables" / "replay_gross_semantic_sentinels.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    controlled_rows = [item.to_mapping() for item in controlled_metrics]
    with (output / "tables" / "controlled_float32_float64_operation_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(controlled_rows[0]))
        writer.writeheader()
        writer.writerows(controlled_rows)
    route_rows = [item.to_mapping() for item in result.route_diagnostics]
    route_fieldnames = list(route_rows[0])
    with (output / "tables" / "router_order_diagnostics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=route_fieldnames)
        writer.writeheader()
        writer.writerows({
            key: json.dumps(value, separators=(",", ":")) if isinstance(value, list) else value
            for key, value in row.items()
        } for row in route_rows)
    worst = max(result.boundary_audits, key=lambda item: item.comparison.absolute_error_max)
    display_status = (
        "FULL-HEAD DIAGNOSTIC"
        if result.complete_final_logits
        else "PARTIAL DIAGNOSTIC"
    )
    route_report = "\n".join(
        f"- Layer {item.layer}: set matches=true; order matches="
        f"{str(item.route_order_matches).lower()}; captured route="
        f"{list(item.captured_route)}; continuous ranking="
        f"{list(item.continuous_ranked_route)}; membership gap="
        f"{item.membership_gap:.9g}."
        for item in result.route_diagnostics
    )
    report = (
        "# Genuine two-layer replay\n\n"
        f"Status: {display_status}\n\nToken position: {result.token_position}\n\n"
        f"Complete final-logit rows: {str(result.complete_final_logits).lower()} "
        f"({len(result.requested_output_rows)}/{result.arithmetic_metadata.vocabulary_rows})\n\n"
        f"Gross semantic sentinels passed: {len(result.boundary_audits)}\n\n"
        f"Controlled float32/float64 operation fixtures: {len(controlled_metrics)} "
        "(diagnostic only; no Gate-A threshold selected).\n\n"
        "Gate-A replay agreement passed: false\n\n"
        "Scientific use authorized: false\n\n"
        "## Router diagnostics\n\n"
        f"{route_report}\n\n"
        f"Worst gross semantic-sentinel deviation: ordinal {worst.ordinal} ({worst.role}), "
        f"max={worst.comparison.absolute_error_max:.9g}.\n\n"
        "This is a pre-Gate-A gross semantic diagnostic, not a replay-agreement "
        "result, evidence grade, or certificate. "
        "The continuous float64 replay and captured empirical backend are separate "
        "arithmetic contracts. The gross sentinels are not scale-aware Gate-A "
        "thresholds or universal arithmetic bounds.\n"
    )
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    (output / "STATUS.md").write_text(
        "# Status\n\n"
        f"status: {result.status}\n"
        f"scientific_use_authorized: {str(result.scientific_use_authorized).lower()}\n"
        f"semantic_sentinel_passed: {str(result.semantic_sentinel_passed).lower()}\n"
        "gate_a_replay_agreement_passed: false\n"
        "gate_a_threshold_selected: false\n"
        f"complete_final_logits: {str(result.complete_final_logits).lower()}\n",
        encoding="utf-8",
    )
    provenance = {
        "schema": "rankbounds-genuine-replay-provenance-v2",
        "model_sha256": result.model_sha256,
        "manifest_sha256": result.manifest_sha256,
        "graph_sha256": result.graph_sha256,
        "capture_map_sha256": result.capture_map_sha256,
        "llama_cpp_commit": result.llama_cpp_commit,
        "evidence_grade": result.evidence_grade,
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "resolved_config.json").write_text(
        json.dumps(
            {
                "schema": "rankbounds-genuine-replay-resolved-config-v2",
                "token_position": result.token_position,
                "requested_output_rows": list(result.requested_output_rows),
                "arithmetic_contracts": [
                    ArithmeticContract.CONTINUOUS_FLOAT64.value,
                    ArithmeticContract.CAPTURED_EMPIRICAL_BACKEND.value,
                ],
                "fixed_route": True,
                "complete_vocabulary": result.complete_final_logits,
                "scale_aware_boundary_telemetry_schema": SCALE_AWARE_TELEMETRY_SCHEMA,
                "controlled_operation_telemetry_schema": CONTROLLED_OPERATION_TELEMETRY_SCHEMA,
                "gate_a_threshold_selected": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def write_genuine_result(result: GenuineReplayResult, output_directory: Path) -> None:
    """Transactionally publish a sentinel-only replay diagnostic."""

    validate_genuine_result(result)
    output = Path(output_directory).resolve()
    _require(not output.exists(), f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent)
    )
    published = False
    try:
        _write_result_tree(result, staging)
        _require(not output.exists(), f"output directory appeared during staging: {output}")
        staging.rename(output)
        published = True
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)


def _parse_rows(value: str) -> tuple[int, ...]:
    try:
        rows = tuple(int(item) for item in value.split(",") if item != "")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("output rows must be comma-separated integers") from exc
    if not rows:
        raise argparse.ArgumentTypeError("at least one output row is required")
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-directory", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--token-position", required=True, type=int)
    rows = parser.add_mutually_exclusive_group(required=True)
    rows.add_argument("--output-rows", type=_parse_rows)
    rows.add_argument("--all-output-rows", action="store_true")
    parser.add_argument("--rows-per-chunk", type=int, default=128)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = args.output_directory.resolve()
    if output.exists():
        raise GenuineReplayError(f"output directory already exists: {output}")
    model = args.model.resolve(strict=True)
    _require(model.is_file(), "authoritative GGUF is not a file")
    index = read_gguf_index(model)
    reader = ReadOnlyGGUFTensorReader(index)
    model_binding = authenticate_model_reader(reader)
    capture = assemble_raw_capture(
        args.capture_directory,
        expected_manifest_sha256=_hex_sha256(args.manifest_sha256.lower(), "manifest_sha256"),
        expected_model_sha256=EXPECTED_MODEL_SHA256,
        expected_llama_cpp_commit=EXPECTED_LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=EXPECTED_CAPTURE_MAP_SHA256,
        expected_graph_sha256=EXPECTED_GRAPH_SHA256,
    )
    requested_rows: Iterable[int] = (
        range(QwenGeometryExpectations().vocabulary_rows)
        if args.all_output_rows
        else args.output_rows
    )
    result = replay_authenticated_suffix(
        capture,
        reader,
        token_position=args.token_position,
        requested_output_rows=requested_rows,
        rows_per_chunk=args.rows_per_chunk,
        model_binding=model_binding,
    )
    result = finalize_model_reverification(result, reader, model_binding)
    write_genuine_result(result, output)
    print(json.dumps({
        "status": result.status,
        "scientific_use_authorized": result.scientific_use_authorized,
        "boundaries": len(result.boundary_audits),
        "output_directory": str(output),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "ArithmeticMetadata",
    "AuthenticatedModelBinding",
    "BoundaryAudit",
    "BoundarySemanticSentinel",
    "BOUNDARY_SEMANTIC_SENTINELS",
    "EVIDENCE_GRADE",
    "EXPECTED_BOUNDARY_AUDIT_ROLES",
    "EXPECTED_CAPTURE_MAP_JSON_SHA256",
    "EXPECTED_CAPTURE_MAP_SHA256",
    "EXPECTED_GRAPH_SHA256",
    "GenuineReplayError",
    "GenuineReplayResult",
    "RouteDiagnostic",
    "ORDINAL_ROLES",
    "OrdinalRole",
    "ReplayAuditor",
    "UnsupportedOrdinalError",
    "authenticate_arithmetic_metadata",
    "authenticate_model_reader",
    "authenticate_ordinal_roles",
    "attention_qk_scores_float64",
    "finalize_model_reverification",
    "ggml_attention_probabilities",
    "ggml_attention_scores",
    "ggml_gdn_state",
    "ggml_heads",
    "ggml_layer39_key_cache",
    "ggml_layer39_value_cache",
    "ggml_ne1_singleton_vector",
    "ggml_ne0_ne1_to_rows",
    "ggml_vector",
    "main",
    "replay_authenticated_suffix",
    "replay_requested_output_rows",
    "split_layer39_joint_q_gate",
    "softmax_ext_from_exact_operand_float64",
    "validate_semantic_sentinel_inventory",
    "validate_genuine_result",
    "semantic_sentinel_boundary_audit",
    "verify_observed_rope_semantics",
    "write_genuine_result",
]
