"""Parse both launch commands without creating an engine or loading weights."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
from sglang.srt.weight_cache.daemon import WeightCacheDaemonArgs
from sglang.srt.weight_cache.protocol import is_ipc_quant_supported
from sglang.srt.server_args import prepare_server_args
from sglang.srt.platforms import current_platform

parser = argparse.ArgumentParser(add_help=False)
WeightCacheDaemonArgs.add_cli_args(parser)
worker, args = parser.parse_known_args(sys.argv[1:])
assert worker.gpu_id is None and worker.tp_rank is None
assert args == sys.argv[1:]
cfg = json.loads((Path(args[args.index("--model-path")+1]) / "config.json").read_text())
assert cfg["model_type"] == "deepseek_v41"
q = cfg["quantization_config"]
assert is_ipc_quant_supported("compressed-tensors", q)
bad = copy.deepcopy(q)
bad["config_groups"]["group_int4_routed_experts"]["weights"]["num_bits"] = 8
assert not is_ipc_quant_supported("compressed-tensors", bad)
del os.environ["SGLANG_HCU_DSV41_W4A8_IPC"]
assert not is_ipc_quant_supported("compressed-tensors", q)
os.environ["SGLANG_HCU_DSV41_W4A8_IPC"] = "1"
ids = [current_platform.get_device_uuid(i) for i in range(8)]
assert len(set(ids)) == 8
placement = json.loads(Path(args[args.index("--init-expert-location")+1]).read_text())
rows = placement["physical_to_logical_map"]
assert rows and all(len(row) == cfg["text_config"]["n_routed_experts"] + 64 for row in rows)
for role, flags in [("daemon", []), ("client", ["--weight-cache-mode", "client"])]:
    parsed = prepare_server_args(flags + args)
    print(role, "arguments OK")
print("W4A8 check passed (no model load, no IPC transfer)")
