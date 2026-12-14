import copy
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# ---------- 공통 설정 ----------
X, y = load_digits(return_X_y=True)
X = X / 16.0                                  
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, train_size=1280, stratify=y, random_state=42)   
X_tr, X_te = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(X_te, dtype=torch.float32)
y_tr, y_te = torch.tensor(y_tr), torch.tensor(y_te)

torch.manual_seed(0)
base_model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
INIT_STATE = copy.deepcopy(base_model.state_dict())      
criterion = nn.CrossEntropyLoss()                    
EPOCHS, LR = 5, 0.1


def train(micro_bs, accum_steps, scale_loss=True, epochs=EPOCHS, stop_after=None):
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
    model.load_state_dict(INIT_STATE)                   
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.0)
    steps, W_first32, seen = 0, None, 0
    opt.zero_grad()
    for _ in range(epochs):
        for i in range(0, len(X_tr), micro_bs):
            xb, yb = X_tr[i:i + micro_bs], y_tr[i:i + micro_bs]
            loss = criterion(model(xb), yb)
            if scale_loss:
                loss = loss / accum_steps                
            loss.backward()                              
            seen += len(xb)
            if (seen // micro_bs) % accum_steps == 0:    
                opt.step()                              
                opt.zero_grad()                          
                steps += 1
            if seen == 32:                             
                W_first32 = model[0].weight.detach().clone()
            if stop_after is not None and seen >= stop_after:
                return W_first32, steps, model
    return W_first32, steps, model


def n_correct(model):
    with torch.no_grad():
        return (model(X_te).argmax(1) == y_te).sum().item()


if __name__ == "__main__":
    WA, sA, mA = train(32, 1)       
    WB, sB, mB = train(8, 1)        
    WC, sC, mC = train(8, 4)        

    dB = (WA - WB).abs().max().item()
    dC = (WA - WC).abs().max().item()
    print("=== 첫 32장 후 A와의 최대 가중치 차이 ===")
    print(f"A vs B: {dB:.3e}")
    print(f"A vs C: {dC:.3e}")

    print("\n=== 5에포크 학습 후 (테스트 517장) ===")
    print(f"{'방법':<4}{'첫32장 후 A와 차이':>20}{'총 갱신':>8}{'정답':>8}{'정확도':>9}")
    for name, d, s, m in [("A", 0.0, sA, mA), ("B", dB, sB, mB), ("C", dC, sC, mC)]:
        c = n_correct(m)
        print(f"{name:<4}{d:>20.3e}{s:>8}{c:>5}/517{c / 517 * 100:>8.2f}%")

    # ---------- 처음 32장만 ----------
    print("\n=== 4장 조건 (처음 32장만, 8묶음 누적, 손실/8) ===")
    W4, s4, _ = train(4, 8, stop_after=32)
    print(f"갱신 횟수: {s4}")
    print(f"A 대비 최대 가중치 차이: {(WA - W4).abs().max().item():.3e}")

    # 손실 나누기를 빼먹
    W4_bad, s4_bad, _ = train(4, 8, scale_loss=False, stop_after=32)
    print(f"[참고] 손실을 안 나눴을 때 차이: {(WA - W4_bad).abs().max().item():.3e}")
