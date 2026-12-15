"""Small two-process HCU test. No server or checkpoint."""
import sys, subprocess, pickle
from types import SimpleNamespace
from unittest.mock import Mock
import torch
from sglang.srt.layers.engram import _HostTable
from sglang.srt.weight_cache.transport import TorchIpcTransportBackend
from sglang.srt.weight_cache.w4a8 import verify_experts
from sglang.srt.weight_cache.extra_state import export_extra_state, apply_extra_state

torch.cuda.set_device(0)
backend = TorchIpcTransportBackend()
m = torch.nn.Module()
m.quant_method = SimpleNamespace(hcu_w4a8_hipc=True)
m.dispatcher = Mock()
if len(sys.argv) == 1:
    host = _HostTable("per_rank", 65536, "smoke", SimpleNamespace(world_size=8))
    host.bytes.fill_(42)
    m.w4a8_intermediate_size = 2304
    m.w4a8_padded_intermediate_size = 2304
    m.w4a8_ll_padded_intermediate_size = 2304
    for part in ("w13", "w2"):
        w = torch.full((16,16), 27, dtype=torch.int8,device="cuda")
        a = torch.full((524288+16,), 0.25, device="cuda")[:16]
        m.register_parameter(part+"_weight", torch.nn.Parameter(w, requires_grad=False))
        m.register_parameter(part+"_weight_scale", torch.nn.Parameter(a, requires_grad=False))
    torch.cuda.synchronize()
    verify_experts(m,client=False)
    for i in range(2):
        entries = backend.prepare_export({k:(v,True) for k,v in m.named_parameters()})
        extra = export_extra_state(m, backend.export_extra_tensor)
        subprocess.run([sys.executable,"-B",__file__,"attach"], input=pickle.dumps((host.export_ipc(),entries,extra)),check=True,timeout=140)
        print("attach",i+1,"OK",flush=True)
else:
    desc, entries, extra = pickle.load(sys.stdin.buffer)
    host = _HostTable.attach_ipc(desc)
    assert host.layout=="per_rank" and host.device_ptr and host.bytes[4].item()==42
    for key,entry in entries.items():
        m.register_parameter(key,torch.nn.Parameter(backend.import_tensor(entry),requires_grad=False))
    apply_extra_state(m,extra,backend.import_extra_tensor)
    verify_experts(m,client=True)
    assert m.dispatcher.set_quant_config.call_args.args[0]["hcu_w4a8_int8_dispatch"]
    assert m.w2_weight[0,0].item()==27 and m.w13_weight_scale[0].item()==0.25
    print("HSA + HBM + dispatcher OK", flush=True)

# Drop client references while the HIP runtime is still active.
import gc
torch.cuda.synchronize()
del m
if len(sys.argv) == 1:
    del w, a
gc.collect()
torch.cuda.ipc_collect()
torch.cuda.empty_cache()
