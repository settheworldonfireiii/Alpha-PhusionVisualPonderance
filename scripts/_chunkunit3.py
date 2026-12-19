import sys, os, torch; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_alpha as TA
torch.manual_seed(0)
for dt in [torch.float32, torch.bfloat16]:
    m = torch.nn.MultiheadAttention(4096, 32, batch_first=True, dropout=0.1).cuda().to(dt).eval()
    q = torch.randn(144, 1, 4096, device="cuda", dtype=dt); kv = torch.randn(4096, 144, 49, device="cuda", dtype=dt).permute(1, 2, 0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        a = m(query=q, key=kv, value=kv)[0]
        m.__class__ = TA._ChunkMHA; TA._ChunkMHA.CH = 64
        b = m(query=q, key=kv, value=kv)[0]
        m.__class__ = torch.nn.MultiheadAttention
        c = m(query=q[:64], key=kv[:64], value=kv[:64])[0]
    print(dt, "sliced vs full: max abs diff", (a.float() - b.float()).abs().max().item(), "mean abs", a.float().abs().mean().item(),
          "| first slice alone vs full rows", (a[:64].float() - c.float()).abs().max().item())
