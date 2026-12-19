import sys, os, torch; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CF_X"] = "1"
import train_alpha as TA
torch.manual_seed(0)
for dt in [torch.float32, torch.bfloat16]:
    m = torch.nn.MultiheadAttention(512, 16, batch_first=True, dropout=0.1).cuda().to(dt).eval()
    q = torch.randn(5000, 1, 512, device="cuda", dtype=dt); kv = torch.randn(5000, 37, 512, device="cuda", dtype=dt)
    pad = torch.rand(5000, 37, device="cuda") < 0.3; pad[:, 0] = False
    with torch.no_grad():
        a = m(q, kv, kv, key_padding_mask=pad)[0]
        m.__class__ = TA._ChunkMHA; TA._ChunkMHA.CH = 64
        b = m(q, kv, kv, key_padding_mask=pad)[0]
        m.__class__ = torch.nn.MultiheadAttention
    print(dt, "max abs diff", (a.float() - b.float()).abs().max().item(), "max abs", a.float().abs().max().item())
