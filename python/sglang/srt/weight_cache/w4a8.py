"""Post-load invariants for the opt-in HCU DeepSeek V4.1 W4A8 cache."""
import logging
import torch


def verify_experts(model, *, client):
    count = 0
    for name, layer in model.named_modules():
        if not getattr(getattr(layer, "quant_method", None), "hcu_w4a8_hipc", False):
            continue
        if hasattr(layer, "w13_weight_packed") or hasattr(layer, "w2_weight_packed"):
            raise RuntimeError(f"{name}: unexpected unconverted CT weights")
        is_mega_layer = getattr(getattr(layer, "quant_method", None), "use_mega_moe", False)
        if not is_mega_layer:
            size = layer.w4a8_intermediate_size
            if size <= 0 or layer.w4a8_padded_intermediate_size != (size + 127) // 128 * 128:
                raise RuntimeError(f"{name}: invalid W4A8 padding")
        for proj in ("w13", "w2"):
            packed = getattr(layer, proj + "_weight")
            scale = getattr(layer, proj + "_weight_scale")
            if (not packed.is_cuda or not packed.is_contiguous() or
                    scale.device != packed.device or scale.dtype != torch.float32):
                raise RuntimeError(f"{name}.{proj}: invalid packed weights or scales")
            is_mega = getattr(getattr(layer, "quant_method", None), "use_mega_moe", False)
            end = (scale.storage_offset() + scale.numel()) * scale.element_size()
            if not is_mega and (not scale.is_contiguous() or scale.untyped_storage().nbytes() - end < 2**21):
                raise RuntimeError(f"{name}.{proj}: missing 2 MiB scale guard")
        # Only reconstruct the local dispatcher / MegaMoE views. Never repack or rescale IPC tensors.
        if client and getattr(getattr(layer, "quant_method", None), "use_mega_moe", False):
            layer.mega_l1_weights = (layer.w13_weight, layer.w13_weight_scale)
            layer.mega_l2_weights = (layer.w2_weight, layer.w2_weight_scale)
            layer._mega_moe_hcu_w4a8_weights = True
            layer._mega_moe_weights_built = True
        if client and hasattr(layer, "dispatcher"):
            layer.dispatcher.set_quant_config({
                "normal_dispatcher_output_dtype": "int8",
                "low_latency_dispatcher_output_dtype": "int8",
                "hcu_w4a8_int8_dispatch": True,
                "normal_expert_alignment": 256,
                "hcu_w4a8_deepep_ll_producer_event": True,
            })
        count += 1
    if not count:
        raise RuntimeError("No converted W4A8 experts found")
    logging.getLogger(__name__).info("Verified %d W4A8 expert layers (client=%s)", count, client)
