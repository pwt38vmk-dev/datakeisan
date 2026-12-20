# スパースモデリング入門：解説とサンプルプログラム

Dec 20, 2026 · @足立悠成

## はじめに

スパースモデリングは「未知数の大半はゼロである」という仮定を使い、少ないデータから本質的な要素だけを取り出す手法です。本レポートでは理論を整理し、Pythonのサンプルプログラム3本（LASSO回帰、ISTAの自作実装、圧縮センシング）で動作を確かめます。

## スパースモデリングとは

スパースモデリングは、解の大半の成分がゼロ（スパース）だと仮定して、未知数より少ない観測からでも解を一意に絞り込む枠組みです。MRI撮像の高速化、ブラックホール撮像、遺伝子データの変数選択などで使われています。

### 劣決定系と疑似逆行列

観測 y（M個）と未知数 x（N個）が y = Ax で結ばれ、M < N のとき、方程式を満たす解は無数にあります。参考講義が扱うように、ノルム最小の解をラグランジュ未定乗数法で選ぶと疑似逆行列が得られます。

```math
\min_x \tfrac{1}{2}\|x\|_2^2 \ \text{s.t.}\ Ax = y
\;\Longrightarrow\;
x = A^\top (A A^\top)^{-1} y = A^{+} y
```

この最小L2ノルム解はエネルギーを全成分に薄く広げるため、真の解が少数の非ゼロ成分しか持たない場合には復元できません（サンプル3で確認します）。

### L0ノルムとL1ノルム

「非ゼロ成分の個数」を数えるL0ノルムを最小化すれば最もスパースな解が得られますが、組合せ最適化になり計算が現実的ではありません。そこで凸なL1ノルム（絶対値の和）で置き換えます。

```math
\|x\|_0 = \#\{i : x_i \neq 0\}, \qquad \|x\|_1 = \sum_i |x_i|, \qquad \|x\|_2 = \sqrt{\textstyle\sum_i x_i^2}
```

### 幾何的な直観

2次元で考えると、L1ノルムの等高線は座標軸上に角を持つひし形、L2ノルムの等高線は円です。拘束条件 Ax = y（直線）に等高線を広げて最初に接する点が解になります。ひし形は角（どちらかの成分がゼロの点）で接しやすく、円は一般の点で接します。これがL1でスパースな解が得られる理由です。

## 代表的な手法

スパースモデリングの中心は、L1ノルムを罰則に使う LASSO と、それを解く近接勾配法（ISTA / FISTA）です。観測にノイズがない場合は、制約付きの基底追跡として解きます。

| 手法 | 解く問題 | 特徴 |
| --- | --- | --- |
| LASSO | 二乗誤差 + λ × L1ノルム の最小化 | λ を大きくするほど係数がゼロになり、変数選択が自動で行われる |
| ISTA | LASSO を勾配ステップ＋軟しきい値で反復的に解く | 実装が数行で済む。誤差は反復回数 k に対して O(1/k) で減る |
| FISTA | ISTA に慣性（加速）項を加えたもの | 計算量はほぼ同じで、誤差は O(1/k²) で減る |
| 基底追跡 | Ax = y の制約下で L1ノルムを最小化 | 線形計画問題に帰着できる。ノイズなしの圧縮センシングで使う |

### LASSO

```math
\hat{x} = \arg\min_x \; \tfrac{1}{2}\|y - Ax\|_2^2 + \lambda \|x\|_1
```

λ は正則化の強さです。実務では交差検証（scikit-learn の LassoCV）で決めます。L2罰則のリッジ回帰は係数を小さくするだけでゼロにはしない点が LASSO との違いです。

### ISTA と FISTA

L1ノルムは原点で微分できないため、勾配法をそのまま使えません。ISTA は「二乗誤差の勾配ステップ」と「L1ノルムの近接写像（軟しきい値関数）」を交互に適用します。L は AᵀA の最大固有値（A の最大特異値の2乗）です。

```math
x^{(k+1)} = S_{\lambda/L}\!\left(x^{(k)} - \tfrac{1}{L} A^\top (A x^{(k)} - y)\right),
\qquad
S_t(z) = \operatorname{sign}(z)\max(|z| - t,\, 0)
```

軟しきい値関数は、絶対値が t 以下の成分をちょうどゼロにし、それ以外を t だけ原点に寄せます。これがスパースな解を生む仕組みです。

### 圧縮センシング

信号が K 個の非ゼロ成分しか持たず、観測行列 A がランダム（ガウス行列など）であれば、観測数 M がおおむね K log(N/K) の定数倍あれば、基底追跡で信号を正確に復元できることが知られています。

```math
\min_x \|x\|_1 \ \text{s.t.}\ Ax = y
```

## サンプル1：LASSO回帰による変数選択

30個の特徴量のうち5個だけが効くデータで、最小二乗法（OLS）・リッジ回帰・LASSO の係数を比べます。サンプルはすべて同梱のノートブック sparse\_modeling.ipynb に入っており、上から順に実行すれば動きます。

最初に共通の準備セルを実行します。

```python
# 共通の準備
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LassoCV, lasso_path

np.set_printoptions(precision=3, suppress=True)
```

```python
# --- サンプル1: LASSO回帰による変数選択 ---
rng = np.random.default_rng(0)
n, p, k = 50, 30, 5                      # サンプル数, 特徴量数, 真に効く特徴量の数
X = rng.standard_normal((n, p))
w_true = np.zeros(p)
support = rng.choice(p, k, replace=False)
w_true[support] = rng.uniform(1.0, 3.0, k) * rng.choice([-1, 1], k)
y = X @ w_true + 0.5 * rng.standard_normal(n)

lasso_cv = LassoCV(cv=5, random_state=0).fit(X, y)   # 交差検証で正則化の強さを選ぶ
print(f"LassoCV が選んだ alpha = {lasso_cv.alpha_:.4f}")

models = {
    "OLS": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=lasso_cv.alpha_),
}
print("真の非ゼロ位置:", np.sort(support))
for name, m in models.items():
    m.fit(X, y)
    nz = np.flatnonzero(np.abs(m.coef_) > 1e-6)
    err = np.linalg.norm(m.coef_ - w_true)
    print(f"{name:5s}: 非ゼロ係数 {len(nz):2d}/{p}  係数誤差 {err:.3f}")
print("Lasso が残した位置:", np.flatnonzero(np.abs(models["Lasso"].coef_) > 1e-6))

# 図1: 真の係数と推定係数
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5), sharey=True)
for ax, (name, m) in zip(axes, models.items()):
    ax.stem(w_true, linefmt="C7-", markerfmt="C7o", basefmt=" ", label="true")
    ax.plot(m.coef_, "C3x", ms=8, label=name)
    ax.set_title(name); ax.set_xlabel("feature index"); ax.legend()
axes[0].set_ylabel("coefficient")
plt.tight_layout(); plt.show()

# 図2: 正則化パス（alpha を変えたときの係数の動き）
alphas, path, _ = lasso_path(X, y, alphas=np.logspace(-3, 1, 100))
plt.figure(figsize=(7, 4))
plt.semilogx(alphas, path.T)
plt.axvline(lasso_cv.alpha_, color="k", ls="--", label="alpha chosen by CV")
plt.xlabel("alpha (regularization strength)"); plt.ylabel("coefficient")
plt.title("Lasso path"); plt.legend(); plt.show()
```

### 実行結果

```text
LassoCV が選んだ alpha = 0.0620
真の非ゼロ位置: [ 5 18 19 20 23]
OLS  : 非ゼロ係数 30/30  係数誤差 0.523
Ridge: 非ゼロ係数 30/30  係数誤差 0.654
Lasso: 非ゼロ係数 10/30  係数誤差 0.197
Lasso が残した位置: [ 1  2  5  7 13 18 19 20 23 25]
```

![図1 真の係数と推定係数（OLS / Ridge / Lasso）](figures/fig1.webp)

図1：真の係数（灰色）と推定係数（赤い×）。OLS とリッジは全係数が非ゼロ、Lasso は無関係な係数をほぼゼロにしている。

![図2 Lasso の正則化パス](figures/fig2.png)

図2：Lasso の正則化パス。破線は交差検証で選んだ alpha = 0.062。

### 確認するポイント

- OLS とリッジは30個すべての係数が非ゼロになり、LASSO だけが少数の係数を残すか
- LASSO が残した位置が「真の非ゼロ位置」と一致しているか
- 正則化パスで alpha を大きくすると係数が1つずつゼロに落ちていくか

### 考察

LASSO の係数誤差は 0.197 で、OLS（0.523）の約4割、リッジ（0.654）の約3割に収まりました。OLS とリッジは30個すべての係数が非ゼロで、効かない25個の特徴量にも小さな値が残っています。

LASSO は真の非ゼロ位置5個（5, 18, 19, 20, 23）をすべて残しました。一方で、1, 2, 7, 13, 25 の5個も残っており、完全な変数選択にはなっていません。ただし図1のとおり、これらの係数はゼロに近い小さな値です。

交差検証は予測誤差が最小になる alpha を選ぶため、変数選択としては小さめの alpha になりやすい傾向があります。図2の正則化パスでは、alpha が 0.1〜0.15 を超えると小さな係数がすべてゼロになり、真の5個だけが残ります。真の5個は alpha が 1〜3 程度になるまで残り、効きの大きい係数ほど最後まで残ります。

L1罰則は係数を一律に原点へ縮めるため、残った係数もわずかに小さく推定されます（縮小バイアス）。変数選択の後に、選ばれた変数だけで最小二乗法をやり直すと、このバイアスを除けます。

## サンプル2：ISTA / FISTA の自作実装

LASSO の目的関数を ISTA と FISTA で最小化し、scikit-learn の Lasso と結果を照合します。データはサンプル1の X, y を使うので、サンプル1を実行してから動かしてください。

scikit-learn の Lasso は目的関数を (1/2n)‖y − Xw‖² + α‖w‖₁ と定義しているため、自作版の λ と α = λ / n で対応させています。

```python
# --- サンプル2: ISTA / FISTA の自作実装 ---
def soft_threshold(z, t):
    """L1ノルムの近接写像（軟しきい値関数）"""
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)

def objective(A, y, x, lam):
    return 0.5 * np.sum((A @ x - y) ** 2) + lam * np.sum(np.abs(x))

def ista(A, y, lam, n_iter=300):
    L = np.linalg.norm(A, 2) ** 2          # 勾配のリプシッツ定数（最大特異値の2乗）
    x = np.zeros(A.shape[1])
    hist = []
    for _ in range(n_iter):
        x = soft_threshold(x - A.T @ (A @ x - y) / L, lam / L)
        hist.append(objective(A, y, x, lam))
    return x, np.array(hist)

def fista(A, y, lam, n_iter=300):
    L = np.linalg.norm(A, 2) ** 2
    x = np.zeros(A.shape[1]); z = x.copy(); t = 1.0
    hist = []
    for _ in range(n_iter):
        x_new = soft_threshold(z - A.T @ (A @ z - y) / L, lam / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = x_new + (t - 1) / t_new * (x_new - x)   # 慣性（加速）項
        x, t = x_new, t_new
        hist.append(objective(A, y, x, lam))
    return x, np.array(hist)

# 図3: 軟しきい値関数の形
zz = np.linspace(-3, 3, 400)
plt.figure(figsize=(4, 4))
plt.plot(zz, soft_threshold(zz, 1.0), label="soft threshold (t=1)")
plt.plot(zz, zz, "k:", label="identity")
plt.axhline(0, color="gray", lw=0.5); plt.axvline(0, color="gray", lw=0.5)
plt.legend(); plt.title("Soft thresholding"); plt.show()

# サンプル1と同じデータで実行し scikit-learn と比較
lam = 2.0
x_ista, h_ista = ista(X, y, lam)
x_fista, h_fista = fista(X, y, lam)
_, h_ref = fista(X, y, lam, n_iter=5000)     # 十分反復した値を最適値 F* の代わりに使う
F_star = h_ref[-1]

# scikit-learn の目的関数は (1/2n)||y - Xw||^2 + alpha||w||_1 なので alpha = lam / n
sk = Lasso(alpha=lam / n, fit_intercept=False, tol=1e-10, max_iter=100000).fit(X, y)
print("ISTA  と sklearn の係数差(最大):", np.max(np.abs(x_ista - sk.coef_)))
print("FISTA と sklearn の係数差(最大):", np.max(np.abs(x_fista - sk.coef_)))
print("FISTA の非ゼロ位置:", np.flatnonzero(np.abs(x_fista) > 1e-6))

# 図4: 収束の速さ
plt.figure(figsize=(6, 4))
plt.semilogy(np.maximum(h_ista - F_star, 1e-16), label="ISTA")
plt.semilogy(np.maximum(h_fista - F_star, 1e-16), label="FISTA")
plt.xlabel("iteration"); plt.ylabel("F(x_k) - F*")
plt.title("Convergence"); plt.legend(); plt.show()
```

### 実行結果

```text
ISTA  と sklearn の係数差(最大): 2.5576283452233284e-10
FISTA と sklearn の係数差(最大): 2.1882297918107696e-09
FISTA の非ゼロ位置: [ 1  2  3  4  5  7 13 18 19 20 22 23 24 25 27]
```

![図3 軟しきい値関数](figures/fig3.png)

図3：軟しきい値関数（t = 1）。|z| ≤ 1 がゼロに潰される。

![図4 ISTA と FISTA の収束](figures/fig4.png)

図4：目的関数の誤差 F(x\_k) − F\* の推移（縦軸は対数）。

### 確認するポイント

- 自作の ISTA / FISTA と scikit-learn の係数差が十分小さいか（実装が正しいことの確認）
- 収束曲線で、同じ反復回数なら FISTA のほうが F(x\_k) − F\* が速く小さくなるか
- 軟しきい値関数で、|z| ≤ 1 の区間がちょうどゼロになっているか

### 考察

自作の ISTA / FISTA は scikit-learn の Lasso と係数の差が最大でも 10⁻⁹ 程度で、実装は正しく動いています。図3のとおり、軟しきい値関数は |z| ≤ 1 の区間をちょうどゼロにし、それ以外を 1 だけ原点に寄せています。

図4では、反復の前半は FISTA が明らかに速く進みました。誤差 10⁻² に届くまでに FISTA は約20回、ISTA は約40回かかっています。ところが約100回目以降は ISTA が追いつき、両者とも200〜250回で計算機の精度の限界（約 10⁻¹⁵）に達しました。

これには2つの理由があります。1つ目は、FISTA が目的関数を単調には減らさず、慣性項のために値が波打つことです。2つ目は、このデータは n = 50 > p = 30 で目的関数が強凸になるため、ISTA も O(1/k) より速い一次（線形）収束をすることです。O(1/k) と O(1/k²) は最悪の場合の保証で、問題の性質によって実際の差は変わります。波打ちを抑えるには、目的関数が増えたら慣性をリセットする「リスタート付き FISTA」が使えます。

FISTA の非ゼロ位置は15個で、サンプル1の LASSO（10個）より多くなりました。λ = 2 は α = λ / n = 0.04 に相当し、交差検証で選んだ 0.062 より正則化が弱いためです。図2の正則化パスとも一致する結果です。

## サンプル3：圧縮センシングによるスパース信号の復元

長さ N = 256、非ゼロ成分 K = 10 の信号を、M = 80 個のランダム観測から復元します。疑似逆行列による最小L2ノルム解（参考講義の方法）と、基底追跡による最小L1ノルム解を比べ、さらに観測数 M を 10〜120 で変えて復元の成功率を調べます。

基底追跡は x = u − v（u, v ≥ 0）と置くと線形計画問題になるため、scipy の linprog で解いています。成功率の実験は線形計画を240回解くので、数十秒程度かかることがあります。

```python
# --- サンプル3: 圧縮センシングによるスパース信号の復元 ---
def basis_pursuit(A, y):
    """min ||x||_1  s.t.  Ax = y を線形計画問題として解く（x = u - v, u, v >= 0）"""
    m, N = A.shape
    c = np.ones(2 * N)
    res = linprog(c, A_eq=np.hstack([A, -A]), b_eq=y, bounds=(0, None), method="highs")
    return res.x[:N] - res.x[N:]

rng = np.random.default_rng(1)
N, M, K = 256, 80, 10                    # 信号長, 観測数, 非ゼロ数
x_true = np.zeros(N)
x_true[rng.choice(N, K, replace=False)] = rng.standard_normal(K)
A = rng.standard_normal((M, N)) / np.sqrt(M)   # ランダム観測行列
y_obs = A @ x_true                              # 観測は M=80 個（未知数 N=256 より少ない）

x_l2 = np.linalg.pinv(A) @ y_obs        # 最小L2ノルム解（疑似逆行列）
x_l1 = basis_pursuit(A, y_obs)          # 最小L1ノルム解（基底追跡）

for name, x_hat in [("L2 (pinv)", x_l2), ("L1 (BP)", x_l1)]:
    rel = np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true)
    print(f"{name:10s}: 相対誤差 {rel:.2e}, 非ゼロ数 {np.sum(np.abs(x_hat) > 1e-6)}")

# 図5: 真の信号と2つの復元結果
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5), sharey=True)
results = [("min L2 norm (pseudo-inverse)", x_l2), ("min L1 norm (basis pursuit)", x_l1)]
for ax, (name, x_hat) in zip(axes, results):
    ax.stem(x_true, linefmt="C7-", markerfmt="C7o", basefmt=" ", label="true")
    ax.plot(x_hat, "C3.", label="estimate")
    ax.set_title(name); ax.set_xlabel("index"); ax.legend()
plt.tight_layout(); plt.show()

# 図6: 観測数 M を変えたときの復元成功率（相対誤差 < 1e-3 を成功とする）
Ms = np.arange(10, 121, 10)
trials = 20
rate = []
for m in Ms:
    ok = 0
    for _ in range(trials):
        xt = np.zeros(N)
        xt[rng.choice(N, K, replace=False)] = rng.standard_normal(K)
        Am = rng.standard_normal((m, N)) / np.sqrt(m)
        xh = basis_pursuit(Am, Am @ xt)
        ok += np.linalg.norm(xh - xt) / np.linalg.norm(xt) < 1e-3
    rate.append(ok / trials)
    print(f"M = {m:3d}: 成功率 {ok / trials:.2f}")

plt.figure(figsize=(6, 4))
plt.plot(Ms, rate, "o-")
plt.xlabel("number of measurements M"); plt.ylabel("success rate")
plt.title(f"Recovery success (N={N}, K={K})"); plt.ylim(-0.05, 1.05); plt.show()
```

### 実行結果

```text
L2 (pinv) : 相対誤差 8.05e-01, 非ゼロ数 256
L1 (BP)   : 相対誤差 7.19e-14, 非ゼロ数 10

M =  10: 成功率 0.00
M =  20: 成功率 0.00
M =  30: 成功率 0.00
M =  40: 成功率 0.20
M =  50: 成功率 0.90
M =  60: 成功率 1.00
M =  70: 成功率 1.00
M =  80: 成功率 1.00
M =  90: 成功率 1.00
M = 100: 成功率 1.00
M = 110: 成功率 1.00
M = 120: 成功率 1.00
```

![図5 最小L2ノルム解と最小L1ノルム解の比較](figures/fig5.webp)

図5：真の信号（灰色）と復元結果（赤）。左が疑似逆行列による最小L2ノルム解、右が基底追跡による最小L1ノルム解。

![図6 観測数 M と復元成功率](figures/fig6.png)

図6：観測数 M と復元成功率（N = 256、K = 10、各 M で20試行）。

### 確認するポイント

- 最小L2ノルム解（疑似逆行列）は全成分が非ゼロになり、真の信号から大きくずれるか
- 最小L1ノルム解は、未知数より少ない80個の観測から真の信号をほぼ正確に復元できるか
- 成功率が M の増加とともに 0 から 1 へ急に切り替わる「相転移」が見られるか、それが何個の観測あたりで起きるか

### 考察

未知数256個に対して観測は80個しかないのに、最小L1ノルム解は相対誤差 7.19 × 10⁻¹⁴ で真の信号を復元しました。これは計算誤差の範囲での完全な復元で、非ゼロ数も真の値と同じ 10 です。

疑似逆行列による最小L2ノルム解は相対誤差 0.805 で、256成分すべてが非ゼロでした。図5のとおり、真の非ゼロ位置では値が小さくなり、その他の位置に小さな値が散らばっています。最小L2ノルム解は条件 Ax = y を満たしたままエネルギーを全成分に均等に分ける解であり、スパース性という事前知識を使えないことが分かります。

復元の成功率は M = 30 まで 0、M = 40 で 0.20、M = 50 で 0.90、M = 60 以上で 1.00 となり、観測数 40〜60 の狭い範囲で失敗から成功に切り替わる相転移が見られました。理論の目安 K log(N/K) は 10 × ln(25.6) ≈ 32 で、その1.5〜2倍程度の観測で確実に復元できています。信号長の約4分の1の観測で済むことになります。

なお、図6では M = 40 が 0.55、M = 50 が 1.00 となっており、出力テキストの値と異なります。別々の実行で得たものと考えられます。各 M の試行は20回しかないため、境界付近の成功率は実行ごとに大きくぶれます。相転移が M = 40〜60 で起きるという結論はどちらの結果でも同じです。

## まとめと発展

スパースモデリングの要点は、L0ノルムの代わりに凸なL1ノルムを最小化することで、計算可能なままスパースな解を得られる点です。本レポートの3つのサンプルは、その効果を「変数選択」「アルゴリズム」「劣決定系の信号復元」の3つの面から確かめる構成になっています。

| サンプル | 主な結果 |
| --- | --- |
| 1. LASSO回帰 | 係数誤差 0.197（OLS 0.523、リッジ 0.654）。真の5変数をすべて残し、非ゼロは30個中10個 |
| 2. ISTA / FISTA | scikit-learn との係数差は最大 2.2 × 10⁻⁹。FISTA は前半の収束が速いが、強凸なこの問題では ISTA も同程度の回数で精度限界に達する |
| 3. 圧縮センシング | 観測80個で未知数256個の信号を相対誤差 7.19 × 10⁻¹⁴ で復元（疑似逆行列は 0.805）。観測数 40〜60 で成功率が 0 から 1 に切り替わる |

3つの結果は、「解がスパースである」という事前知識を L1 ノルムで取り込むと、推定精度が大きく上がることを示しています。一方で、交差検証で選んだ α では余分な変数も残ること、加速法の効果は問題によって変わることも分かりました。

発展として、次のテーマがあります。

- Elastic Net：L1とL2の罰則を組み合わせ、相関の強い特徴量があっても安定して変数を選ぶ
- 全変動（TV）正則化：画像の勾配をスパースとみなし、ノイズ除去や MRI 再構成に使う
- 辞書学習：信号をスパースに表現できる基底（辞書）自体をデータから学習する
- ADMM：制約付きや複合的な正則化を含む問題を分割して解く汎用的な最適化法

## 参考資料

- [東北大ライブ講義 第4回：ラグランジュ未定乗数法で疑似逆行列（YouTube）](https://www.youtube.com/live/oMz0TcH1jDc)
- Beck, A. and Teboulle, M. (2009). A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems. SIAM Journal on Imaging Sciences.
- Candès, E., Romberg, J. and Tao, T. (2006). Robust uncertainty principles. IEEE Transactions on Information Theory.
- Donoho, D. (2006). Compressed sensing. IEEE Transactions on Information Theory.
