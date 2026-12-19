import sys, os, torch; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_alpha as TA
torch.manual_seed(0)
m = torch.nn.MultiheadAttention(512, 16, batch_first=True, dropout=0.1).cuda().float().eval()
f = torch.nn.Sequential(torch.nn.LayerNorm(512), torch.nn.Linear(512, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 512)).cuda().eval()
q = torch.randn(300, 1, 512, device="cuda").to(torch.bfloat16); kv = torch.randn(300, 37, 512, device="cuda").to(torch.bfloat16)
pad = torch.rand(300, 37, device="cuda") < 0.3; pad[:, 0] = False
def go(chunk, grad):
    m.__class__ = TA._ChunkMHA if chunk else torch.nn.MultiheadAttention
    f.__class__ = TA._CkptSeq if chunk else torch.nn.Sequential
    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
        a = m(query=q, key=kv, value=kv, key_padding_mask=pad)[0].squeeze(1)
        return (a + f(a)).float()
for grad in [False, True]:
    a, b = go(False, grad), go(True, grad)
    print("grad", grad, "max abs diff", (a - b).abs().max().item())
