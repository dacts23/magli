export default [
  {
    id: "workflow",
    title: "The Wood workflow at a glance",
    lead: "Follow a Gaussian smooth through basis construction, sum-to-zero absorption, Cholesky solves, continuous REML optimization, and inference.",
    prerequisite: "Foundations introduced overfitting, basis curves, scalar penalties, matrix transposes, normal equations, and QR/Cholesky stability.",
    visual: {
      kind: "workflow",
      title: "Step through all six stages of the Wood pipeline",
      steps: [
        { label: "1 · Basis", title: "Choose basis & penalty matrix S", text: "Select bs ('tp', 'cr', 'cc', 'ps', etc.) and maximum capacity k. Each family supplies columns B(x) and a symmetric quadratic penalty S." },
        { label: "2 · Center", title: "Absorb sum-to-zero & rescale S", text: "QR orthogonal projection Z centers each smooth around zero so it never fights the global intercept; penalty rescaling keeps λ comparable across terms." },
        { label: "3 · Solve", title: "Fixed-λ QR + Cholesky solve", text: "QR compresses X into triangular R; Cholesky factors H = RᵀR + Sλ = LLᵀ to yield β̂, EDF, and log|H| in one pass." },
        { label: "4 · Optimize", title: "Search ρ = log λ via REML", text: "L-BFGS-B optimizes log smoothing parameters using analytic gradients on restricted likelihood ℓᵣ (or GCV.Cp)." },
        { label: "5 · Infer", title: "Build covariances, EDF₁ & tests", text: "Posterior Vp and sandwich Ve supply confidence bands, while Wood's rank-EDF₁ truncated pseudo-inverse gives term p-values." },
        { label: "6 · Inspect", title: "Read summary & diagnostics", text: "Check R²adj, EDF vs. term capacity, 45° observed-vs-fitted, residuals, and boundary band width." },
      ],
    },
    tryThis: [
      "Step 1 → 6 with Next step → to trace how every matrix from Step 2 gets reused through REML and inference.",
      "Notice Step 4 optimizes continuous log λ rather than searching only a small coarse grid.",
    ],
    explanation: [
      {
        heading: "Identifiability and scale invariance up front",
        body: [
          "The Wood workflow starts from the same Gaussian trade-off: fit the data closely (||y − Xβ||²) while penalizing curved patterns (Σ λⱼ βᵀ Sⱼ β). What makes Wood's architecture distinctive is how carefully it separates smooths and tunes λ.",
          "First, every smooth term undergoes sum-to-zero constraint absorption so the global intercept owns the overall level and each smooth captures pure centered shape. Second, Wood rescales each penalty matrix (so ||Sⱼ||₁ matches ||Xⱼ||_∞²) so λ values live on a clean, comparable scale.",
        ],
      },
      {
        heading: "Continuous log-λ optimization via REML",
        body: [
          "Once centered and scaled, the backend treats ρⱼ = log λⱼ as continuous optimization variables minimized by L-BFGS-B using analytic gradients of restricted maximum likelihood (REML), reusing Cholesky factors at each step.",
        ],
      },
    ],
    equationReading: "Minimize data squared error ||y − Xβ||² plus a weighted sum of term penalties λⱼ βᵀSⱼβ across smooth terms.",
    equation: "\\hat{\\boldsymbol\\beta}(\\boldsymbol\\lambda)=\\arg\\min_{\\boldsymbol\\beta}\\left\\{\\|\\mathbf y-X\\boldsymbol\\beta\\|^2+\\sum_j\\lambda_j\\boldsymbol\\beta^\\top S_j\\boldsymbol\\beta\\right\\}",
    symbols: [
      { symbol: "y", meaning: "Observed Gaussian response vector." },
      { symbol: "X", meaning: "Constrained design matrix holding intercept and centered smooth columns." },
      { symbol: "β", meaning: "Combined coefficient vector across intercept and smooth terms." },
      { symbol: "||y − Xβ||²", meaning: "Residual sum of squares measuring training data misfit." },
      { symbol: "Sⱼ", meaning: "Rescaled symmetric penalty matrix attached to smooth term j." },
      { symbol: "λⱼ", meaning: "Positive smoothing weight optimized automatically in log-λ space." },
    ],
    workedExample: {
      title: "Why penalty rescaling (S.scale) helps REML",
      steps: [
        "Suppose feature 1 has raw penalty entries around 10⁴ while design entries sit near 1.",
        "Wood divides each penalty Sⱼ by its scale ratio before fitting, keeping optimal ρ = log λ comfortably inside [−15, 25] regardless of raw units.",
      ],
    },
    code: "from magli.wood import LinGAM\n\nmodel = LinGAM(k=10, bs='cr', method='REML')\nmodel.fit(x, y)\nprint('Estimated lam:', model.lam)\nprint(model.summary())",
    checks: [
      {
        kind: "predict",
        question: "Why does the Wood pipeline default to optimizing ρ = log λ continuously rather than keeping λ fixed at 1?",
        options: [
          "Signal curvature and noise require data-driven λ",
          "Fixing λ = 1 breaks sum-to-zero centering",
          "REML turns Gaussian models into classifiers",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: the right smoothing strength depends on signal curvature vs. noise level, so REML adapts λ automatically.",
          "Constraint absorption is purely geometric on X and holds cleanly for any λ ≥ 0.",
          "magli.wood models remain continuous Gaussian LinGAM fits regardless of how λ is chosen.",
        ],
      },
      {
        kind: "misconception",
        question: "In Wood's workflow, what happens if an entire response vector y is shifted upward by +100 before refitting?",
        options: [
          "REML multiplies curvature penalties sharply to match the offset",
          "Intercept absorbs +100 while the centered smooth stays intact",
          "All smoothing parameters λ are clamped automatically to zero",
        ],
        answer: 1,
        optionFeedback: [
          "Constant offsets lie in the intercept, leaving smooth curvature penalties completely unaffected.",
          "Right: sum-to-zero absorption isolates centered smooth shapes from overall baseline shifts.",
          "Smoothing parameters depend on signal shape vs. noise variance, not constant vertical shifts.",
        ],
      },
    ],
  },
  {
    id: "basis-continuous",
    title: "Continuous thin-plate & shrinkage bases (tp, ts)",
    lead: "Thin-plate regression splines derive optimal wiggliness directly from continuous curvature ∫ f''(x)² dx—without choosing knot locations by hand.",
    prerequisite: "You know a basis gives k building-block curves Bⱼ(x) whose weights βⱼ form f(x).",
    visual: {
      kind: "wood-basis",
      title: "Inspect tp and ts: switch between fitted curve and centered basis shapes Bⱼ(x)",
      families: ["tp", "ts"],
      note: "Notice how tp basis curves span the whole domain globally as ordered smooth modes rather than narrow bumps.",
    },
    tryThis: [
      "Switch 'Show' from 'Fitted smooth curve' to 'Centered basis functions Bⱼ(x)' to see global oscillatory eigenmodes from smooth to wiggly.",
      "Compare 'tp' (null dim = 2) with shrinkage 'ts' (null dim = 0) in the metric bar.",
    ],
    explanation: [
      {
        heading: "Solving a continuous bending-energy problem directly",
        body: [
          "Think of bending a thin steel ruler over data pins: nature bends the ruler to minimize total continuous curvature energy ∫ f''(x)² dx. Solving that variational calculus problem places radial basis pieces η(|x − xᵢ|) = |x − xᵢ|³ / 12 at every data point plus a flat linear trend [1, x].",
          "Instead of carrying all n knots around, Wood's thin-plate regression spline (bs='tp') runs a clean eigendecomposition and keeps only the k−1 smoothest global oscillation modes (leaving [1, x] unpenalized). You never have to pick interior knot locations!",
        ],
      },
      {
        heading: "Standard tp vs. shrinkage ts",
        body: [
          "Under bs='tp', flat lines stay completely unpenalized (null space dimension 2, or 1 after centering leaves a sloped line untaxed). Under bs='ts', Wood uplifts the zero penalty eigenvalues slightly (ev₀ = 0.1 × first nonzero eigenvalue), letting an uninformative smooth shrink all the way down to zero.",
        ],
      },
    ],
    equationReading: "A thin-plate smooth combines low-rank radial eigenmodes weighted against continuous second-derivative bending energy βᵀSβ = ∫ f''(x)² dx.",
    equation: "\\text{Penalty} = \\lambda \\int f''(x)^2\\,dx = \\lambda\\boldsymbol\\beta^\\top S\\boldsymbol\\beta, \\qquad \\eta(r) = \\frac{|r|^3}{12}",
    symbols: [
      { symbol: "tp", meaning: "Thin-plate regression spline: knot-free eigen-truncated radial basis." },
      { symbol: "ts", meaning: "Shrinkage thin-plate spline: penalizes linear trends lightly too (null dim 0)." },
      { symbol: "η(|r|)", meaning: "1D cubic thin-plate radial kernel joining points cleanly." },
      { symbol: "S", meaning: "Bending-energy quadratic matrix translating ∫ f''(x)² dx to βᵀSβ." },
    ],
    workedExample: {
      title: "How n observations shrink to k eigen-columns in tp",
      steps: [
        "1. Form radial kernel matrix Eᵢⱼ = |xᵢ − xⱼ|³ / 12 and linear columns T = [1, x].",
        "2. Compute eigendecomposition of E and keep only the top k modes (plus T), truncating tiny high-frequency wiggles automatically.",
        "3. Apply a tiny linear orthogonal projection away from T so the penalty matrix acts cleanly only on bent shapes (unless ts uplifts those zeros).",
      ],
    },
    code: "tp_model = LinGAM(k=8, bs='tp').fit(x, y)\nts_model = LinGAM(k=8, bs='ts').fit(x, y)  # shrinks flat noise toward 0",
    checks: [
      {
        kind: "predict",
        question: "You fit y = 0 + pure random noise (no real trend or curve) with a single smooth. Which basis can shrink EDF all the way toward 0?",
        options: [
          "bs='ts', lifting zero eigenvalues so slopes shrink too",
          "bs='tp', because thin plates carry no linear null space",
          "Neither—REML forces every smooth to spend at least 2 EDF",
        ],
        answer: 0,
        optionFeedback: [
          "Right: uplifting zero eigenvalues lets large λ pull the entire effect (bend and slope) near zero.",
          "Standard tp leaves linear directions with zero penalty, so a noisy slope retains EDF near 1.",
          "With a shrinkage basis like ts, EDF drops comfortably near zero when there is no signal.",
        ],
      },
      {
        kind: "misconception",
        question: "Why do thin-plate splines (bs='tp') NOT ask you where to place interior knots?",
        options: [
          "The radial kernel truncates eigenmodes from x directly",
          "It fits one unpenalized global polynomial x^k across [0, 1]",
          "It always places evenly spaced knots on integer coordinates",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: Wood ranks continuous bending modes from eigen-decomposition instead of picking manual knots.",
          "Radial kernels avoid wild high-degree polynomial end oscillations.",
          "TP avoids arbitrary coordinate grids cleanly, working identically regardless of predictor spacing.",
        ],
      },
    ],
  },
  {
    id: "basis-knot",
    title: "Knot-based, cyclic & P-spline bases (cr, cs, cc, cp, ps)",
    lead: "Pick explicit geometry when speed, natural linear boundaries, periodic wrap-around, or shrinkage matters.",
    prerequisite: "You saw continuous thin-plate bases; now contrast bases anchored explicitly on knots.",
    visual: {
      kind: "wood-basis",
      title: "Compare cr, cs, cc, cp, and ps—inspect both curves and basis shapes Bⱼ(x)",
      families: ["cr", "cs", "cc", "cp", "ps"],
      note: "Switch Show to 'Centered basis functions Bⱼ(x)' and switch cr vs. cc to see endpoint wrapping!",
    },
    tryThis: [
      "Toggle 'Centered basis functions Bⱼ(x)' and switch from 'cr' to 'cc': watch the rightmost basis curve seamlessly wrap to x = 0!",
      "Compare EDF and null dim across 'cr' (2), 'cc' (1), and 'cs' (0).",
    ],
    explanation: [
      {
        heading: "Natural cubic (cr, cs) vs. cyclic periodic (cc, cp)",
        body: [
          "Cubic regression splines (bs='cr') place knots at quantiles of x (denser where data cluster) and set natural boundary conditions f''(a) = f''(b) = 0, so the curve extrapolates cleanly as a straight line outside the boundaries. Adding cs makes it a shrinkage basis (null dim 0).",
          "For looping variables like hour of day (0 to 23) or wind angle (0° to 360°), standard splines let midnight's left and right sides diverge! Cyclic cubic splines (cc) and cyclic P-splines (cp) tie values, slopes, and curvatures smoothly together so x = b wraps continuously back into x = a.",
        ],
      },
      {
        heading: "Penalized B-splines (ps) inside Wood",
        body: [
          "bs='ps' builds uniform local B-splines penalized by discrete difference matrix D₂ᵀD₂—using Wood's exact REML solver and sum-to-zero centering rather than GCV grid search.",
        ],
      },
    ],
    equationReading: "Each basis family supplies k local knot basis functions Bⱼ(x) and its matching penalty S = DᵀB⁻¹D (for cubic cr) or D₂ᵀD₂ (for ps).",
    equation: "f(x)=\\sum_{j=1}^{k}\\beta_j B_j(x), \\qquad \\text{penalty} = \\lambda\\boldsymbol\\beta^\\top S\\boldsymbol\\beta",
    symbols: [
      { symbol: "cr / cs", meaning: "Natural cubic spline (quantile knots, linear tails); cs adds shrinkage." },
      { symbol: "cc / cp", meaning: "Cyclic cubic / cyclic P-spline joining endpoints smoothly around a loop." },
      { symbol: "ps", meaning: "Uniform B-spline penalized with discrete differences D₂ᵀD₂." },
      { symbol: "Bⱼ(x)", meaning: "Local knot-based basis column j." },
    ],
    workedExample: {
      title: "How cr converts ∫ f''(x)² dx into matrix S = Dᵀ B⁻¹ D",
      steps: [
        "Parametrize a natural cubic spline directly by its curve heights β at the k knot locations.",
        "Tridiagonal knot-continuity matrix B maps second derivatives M at knots via B M = D β, where B and D depend only on knot spacings hⱼ.",
        "Integrating piecewise-linear f''(x)² gives ∫ f''(x)² dx = βᵀ (Dᵀ B⁻¹ D) β = βᵀ S β directly in terms of knot heights β!",
      ],
    },
    code: "cubic  = LinGAM(k=10, bs='cr').fit(x, y)\ncyclic = LinGAM(k=10, bs='cc').fit(x, y)\npspline = LinGAM(k=10, bs='ps').fit(x, y)",
    checks: [
      {
        kind: "predict",
        question: "You model hourly energy load (hour = 0 to 23) using bs='cr' instead of bs='cc'. What artifact can show up at the ends?",
        options: [
          "The fitted curve must stay completely flat between 10:00 and 14:00",
          "Fitted height and slope at 23:00 may fail to join smoothly with 00:00",
          "Quantile knots refuse to accept integer numbers",
        ],
        answer: 1,
        optionFeedback: [
          "bs='cr' handles midday peaks smoothly; the mismatch occurs specifically where the cycle wraps around.",
          "Right: non-cyclic splines treat 0 and 23 as unrelated endpoints, whereas cc ties height, slope, and curvature seamlessly.",
          "cr works fine on integer x—the issue is geometric continuity across the periodic boundary.",
        ],
      },
      {
        kind: "misconception",
        question: "Why does bs='cr' extrapolate as a straight line beyond its extreme data knots rather than bending wildly upward?",
        options: [
          "Natural boundaries enforce f'' = 0 so tails extrapolate linearly",
          "Observations past the outermost quantile knots get dropped to zero",
          "REML trims away the leftmost and rightmost spline knots automatically",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: zero second derivative forces constant slope outside the boundary knots, keeping extrapolation linear.",
          "Observations are never zeroed; boundary physics are built directly into cr's basis.",
          "All k knots stay fixed while natural zero-curvature rules govern the outer segments.",
        ],
      },
    ],
  },
  {
    id: "null-space",
    title: "Null spaces are the shapes penalties ignore",
    lead: "Every shape β that makes Sβ = 0 pays zero penalty tax even if λ climbs to a million—making shrinkage bases and centering essential.",
    prerequisite: "Foundations Lesson 5 introduced discrete [1, −2, 1] differences ignoring straight lines; here we generalize to any penalty matrix S.",
    visual: {
      kind: "null-space",
      title: "Compare constant, linear, and curved coefficients on f(x) and ||D₂β||",
      note: "Watch both the numeric D₂β vector AND the resulting curve f(x) = Bβ for each pattern.",
    },
    tryThis: [
      "Click 'constant' and 'linear': D₂β is all zeros and ||D₂β|| = 0.000, while f(x) is flat or straight!",
      "Click 'curved': D₂β springs to positive 2s and f(x) arches upward—now the penalty tax activates.",
    ],
    explanation: [
      {
        heading: "From D₂β = 0 to general quadratic forms Sβ = 0",
        body: [
          "For any positive semidefinite penalty S, the penalty cost βᵀSβ equals zero whenever Sβ = 0 (its null space 𝒩(S)). Every family defines which shapes sit inside 𝒩(S):",
          "• Standard tp, cr, ps (null dim 2): both constants and tilted linear trends pay zero penalty. Even if λ = 10⁸, linear effects pass freely.\n• Cyclic cc, cp (null dim 1): periodicity bans non-zero linear tilt across boundaries, leaving only flat constants untaxed.\n• Shrinkage ts, cs & random effects re (null dim 0): zero eigenvalues are lifted strictly above 0, so large λ can shrink the whole smooth to zero.",
        ],
      },
      {
        heading: "Why centering leaves a 1D or 0D null space per smooth",
        body: [
          "Because constant shifts belong to the global intercept anyway, sum-to-zero absorption (next lesson!) removes the constant direction from each smooth—reducing tp/cr to null dim 1 (pure slope) and cc to null dim 0!",
        ],
      },
    ],
    equationReading: "The penalty null space is every coefficient pattern β where penalty cost Sβ = 0, such as constants and linear ramps under second differences.",
    equation: "\\mathcal N(S)=\\{\\boldsymbol\\beta:\\boldsymbol\\beta^\\top S\\boldsymbol\\beta = 0 \\iff S\\boldsymbol\\beta=\\mathbf0\\}, \\qquad \\mathcal N(D_2)=\\operatorname{span}\\{\\mathbf1,\\mathbf t\\}",
    symbols: [
      { symbol: "𝒩(S)", meaning: "Null space: coefficient patterns paying zero wiggliness penalty." },
      { symbol: "S", meaning: "Any smooth penalty matrix (continuous ∫ f''² or discrete D₂ᵀD₂)." },
      { symbol: "1", meaning: "Constant coefficient pattern (flat curve)." },
      { symbol: "t", meaning: "Linearly increasing coefficient pattern (sloped straight curve)." },
    ],
    workedExample: {
      title: "Why uplifting tiny eigenvalues creates shrinkage bases (ts / cs)",
      steps: [
        "Take eigendecomposition S = U Λ Uᵀ. In cr or tp, two eigenvalues in Λ equal 0 (constant & linear) while λ₂, λ₃, … > 0 measure curvature.",
        "Shrinkage sets the zero eigenvalue(s) to 0.1 × λ_min_nonzero instead of 0.",
        "Now every nonzero coefficient pays some penalty—letting REML shrink uninformative linear slopes to zero too!",
      ],
    },
    code: "D2 = np.diff(np.eye(6), n=2, axis=0)\nfor name, pat in [('const', np.ones(6)), ('lin', np.arange(6)), ('quad', np.arange(6)**2)]:\n    print(name, 'penalty norm =', np.linalg.norm(D2 @ pat).round(3))",
    checks: [
      {
        kind: "predict",
        question: "Why can an enormous smoothing penalty λ = 10⁷ still leave a clear tilted straight line inside a bs='cr' smooth?",
        options: [
          "Straight lines pay zero cost (Sβ = 0) regardless of λ",
          "REML caps maximum λ at 1.0 before any slopes vanish",
          "bs='cr' drops design columns whenever λ grows huge",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: multiplying zero penalty energy by 10⁷ still costs zero; natural cubic splines never charge straight lines.",
          "REML explores ρ = log λ all the way up to 25 (e²⁵ ≈ 7×10¹⁰).",
          "All columns stay active; the penalty simply forces curved combinations to zero while sparing the linear direction.",
        ],
      },
      {
        kind: "misconception",
        question: "How does a shrinkage basis (bs='cs' or bs='ts') differ from bs='cr' or bs='tp' when the predictor has NO real relationship with y?",
        options: [
          "It forces basis capacity k = 1 before inspecting data",
          "It disables periodic wrap-around boundary constraints",
          "It taxes null-space directions too, shrinking flat noise",
        ],
        answer: 2,
        optionFeedback: [
          "You still choose k as full capacity; shrinkage happens through small nonzero null-space eigenvalues in S.",
          "Boundary wrapping belongs to cc/cp, unrelated to shrinkage.",
          "Right: uplifting null-space zero eigenvalues lets irrelevant smooths shrink cleanly toward zero.",
        ],
      },
    ],
  },
  {
    id: "centering",
    title: "Absorb sum-to-zero constraints into the basis",
    lead: "An uncentered smooth and an intercept can shift constants back and forth endlessly. Orthogonal projection Z removes that ambiguity cleanly.",
    prerequisite: "You know an unpenalized intercept owns the baseline height, while smooths should explain centered curves around it.",
    visual: {
      kind: "centering",
      title: "Toggle Before vs. After projection to watch EVERY basis column center around zero",
      note: "Check both the y = 0 dashed reference line on the plot and the column-means table underneath.",
    },
    tryThis: [
      "Click 'Show before projection': every B-spline sits strictly above y = 0 with positive column means around 0.1–0.2.",
      "Click 'Show after projection': QR drops the constant direction so all 5 projected columns oscillate evenly above and below y = 0 with exact 0.000 means!",
    ],
    explanation: [
      {
        heading: "Why QR(Cᵀ) gives Z = Q[:, 1:] cleanly",
        body: [
          "Think of constraint row C = 1ᵀX (each entry is the sum of one basis column). Saying predictions sum to zero over the data means Cβ = 0—requiring vector β to sit perpendicular to Cᵀ.",
          "Taking a full QR decomposition of column vector Cᵀ aligns Q[:, 0] directly with Cᵀ! Because Q's columns are all mutually perpendicular (orthonormal), the remaining k − 1 columns Z = Q[:, 1:] automatically satisfy C Z = 0. Replacing X with X̃ = XZ and S with S̃ = ZᵀSZ permanently embeds zero-sum into every later solve.",
        ],
      },
      {
        heading: "Note on S.scale and predicting on new points",
        body: [
          "Once centered, Wood rescales each penalty S̃ⱼ by comparing matrix norms (||S̃ⱼ||₁ / ||X̃ⱼ||_∞²) so penalties sit on balanced scales across different features. Crucially, new test points later get multiplied by the SAME training Z matrix—never re-centered around the test sample mean!",
        ],
      },
    ],
    equationReading: "Compute column-sum row C = 1ᵀX so Cβ = 0, then project X and S onto orthogonal basis Z = Q[:, 1:] so X̃ columns always sum to zero.",
    equation: "C=\\mathbf1^\\top X,\\quad C\\boldsymbol\\beta=0 \\quad\\Longrightarrow\\quad \\widetilde X=XZ,\\quad \\widetilde S=Z^\\top SZ,\\quad \\mathbf1^\\top\\widetilde X=\\mathbf0",
    symbols: [
      { symbol: "C", meaning: "1×k constraint row equal to column sums 1ᵀX." },
      { symbol: "Z", meaning: "k×(k−1) orthonormal columns Q[:, 1:] spanning Cβ = 0." },
      { symbol: "X̃", meaning: "Centered k−1 basis columns with exact zero training mean." },
      { symbol: "S, S̃", meaning: "Original and constraint-projected penalty matrices." },
    ],
    workedExample: {
      title: "Why keeping the training Z matters when predicting new x*",
      steps: [
        "At training time, sum-to-zero absorbed Z = Q[:, 1:] subtracts the training basis column averages.",
        "When predicting on one single unseen point x* later, X_test = B(x*) @ Z reuses the exact learned projection.",
        "Re-computing C on new points would shift predictions arbitrarily depending on what points you passed!",
      ],
    },
    code: "C = np.ones((1, B.shape[0])) @ B\nQ, _ = np.linalg.qr(C.T, mode='complete')\nZ = Q[:, 1:]          # k by (k - 1)\nB_centered = B @ Z\nS_centered = Z.T @ S @ Z",
    checks: [
      {
        kind: "predict",
        question: "If a raw smooth starts with k = 10 basis columns and absorbs one sum-to-zero constraint Cβ = 0, how many columns remain in X̃ = XZ?",
        options: [
          "10 columns, because QR projection never removes any basis column",
          "1 column, keeping only a global constant column inside X̃",
          "9 centered columns (k − 1), leaving baseline level to intercept",
        ],
        answer: 2,
        optionFeedback: [
          "Z = Q[:, 1:] drops column 0 of Q, reducing parameter count by 1 per constraint.",
          "The 9 remaining columns capture smooth deviations while the intercept handles the global constant.",
          "Right: removing the 1 constant direction spanned by Q[:, 0] leaves k − 1 = 9 centered columns in Z.",
        ],
      },
      {
        kind: "misconception",
        question: "Two smooth terms f₁(x₁) and f₂(x₂) sit in one additive model without centering. Why is optimization tricky even if total predictions ŷ look great?",
        options: [
          "Uncentered smooths force H = RᵀR + Sλ to double the RSS error",
          "Constants slide freely between f₁, f₂, and intercept identically",
          "Sum-to-zero constraints stop f₁ and f₂ from bending smoothly",
        ],
        answer: 1,
        optionFeedback: [
          "Residuals depend only on predictions ŷ, which remain unchanged under constant swaps.",
          "Correct: without centering, constant offsets can slide arbitrarily between intercept, f₁, and f₂.",
          "Removing constants affects zero curvature—shapes wiggle freely around zero.",
        ],
      },
    ],
  },
  {
    id: "cholesky",
    title: "Solve fixed-λ systems with QR and Cholesky",
    lead: "Once QR compresses X into R, Cholesky takes the triangular square root L of H = RᵀR + Sλ—delivering β̂, log|H|, and EDF in one cheap factorization.",
    prerequisite: "You know why triangular solves avoid explicit matrix inversion.",
    visual: {
      kind: "solver",
      title: "Step through all five matrices in a fixed-λ Cholesky solve",
      steps: [
        { key: "design", label: "1 · X", title: "Centered design matrix X", text: "Intercept plus sum-to-zero constrained basis columns." },
        { key: "r", label: "2 · R (QR)", title: "Upper triangle R from QR", text: "X = QR shrinks all n observations down to a small p×p triangle R." },
        { key: "s_lambda", label: "3 · Sλ", title: "Scaled penalty matrix λS", text: "The current candidate λ scales penalty S before adding to RᵀR." },
        { key: "cholesky", label: "4 · L (Chol)", title: "Lower triangle L where H = LLᵀ", text: "One triangular factorization powers forward/back solves, exact log|H| = 2 Σ log Lᵢᵢ, and EDF!" },
        { key: "coefficients", label: "5 · β̂", title: "Recovered coefficients β̂", text: "Forward solve Lz = RᵀQᵀy followed by back solve Lᵀβ̂ = z gives exact β̂." },
      ],
    },
    tryThis: [
      "Step to '4 · L (Chol)': notice it is strictly lower-triangular (zeros above the diagonal) and read the exact log|H| shown below!",
      "Compare '3 · Sλ' (zero top-left corner for the unpenalized intercept) with '4 · L'.",
    ],
    explanation: [
      {
        heading: "Replacing H⁻¹ with two fast triangular solves",
        body: [
          "Given H = RᵀR + Sλ (symmetric and positive definite whenever λ > 0 breaks remaining redundancy), Cholesky factors H = LLᵀ where L has strictly positive diagonal entries and zeros above the diagonal.",
          "To solve Hβ̂ = LLᵀβ̂ = Xᵀy without ever inverting H: first solve easy forward-substitution Lz = Rᵀ(Qᵀy) top-to-bottom, then solve backward-substitution Lᵀβ̂ = z bottom-to-top!",
        ],
      },
      {
        heading: "Two bonus REML/EDF quantities directly off L",
        body: [
          "Because |H| = |LLᵀ| = |L|² and a triangle's determinant is simply the product of its diagonal entries ∏ Lᵢᵢ, log|H| = 2 Σ log Lᵢᵢ falls out in microseconds! Likewise, solving L against Rᵀ yields EDF = ||L⁻¹ Rᵀ||_F² with zero extra inverses.",
        ],
      },
    ],
    equationReading: "Factor H = LLᵀ via Cholesky, solve Lz = RᵀQᵀy forward then Lᵀβ̂ = z backward, and read log|H| directly off the diagonal of L.",
    equation: "H=R^\\top R+S_{\\boldsymbol\\lambda}=LL^\\top,\\qquad L\\mathbf z=R^\\top(Q^\\top\\mathbf y),\\quad L^\\top\\hat{\\boldsymbol\\beta}=\\mathbf z",
    symbols: [
      { symbol: "R", meaning: "p×p upper-triangular factor from X = QR." },
      { symbol: "Sλ", meaning: "Weighted penalty block λS added to RᵀR." },
      { symbol: "L", meaning: "Lower-triangular Cholesky factor of H (H = LLᵀ)." },
      { symbol: "log|H|", meaning: "Equal to 2 Σ log Lᵢᵢ—directly plugged into REML." },
    ],
    workedExample: {
      title: "Why log|H| = 2 Σ log Lᵢᵢ with no determinant routine",
      steps: [
        "Since H = L · Lᵀ, determinant rule says det(H) = det(L) · det(Lᵀ) = (det L)².",
        "For any triangular matrix L, det(L) is simply the product L₁₁ · L₂₂ · … · Lₚₚ.",
        "Taking logs turns products into sums: log det(H) = 2 Σᵢ log(Lᵢᵢ)—fast and safe against overflow!",
      ],
    },
    code: "Q, R = np.linalg.qr(X, mode='reduced')\nH = R.T @ R + S_lambda\nL = np.linalg.cholesky(H)\nz = np.linalg.solve(L, R.T @ (Q.T @ y))\nbeta = np.linalg.solve(L.T, z)\nlog_det_H = 2.0 * np.sum(np.log(np.diag(L)))",
    checks: [
      {
        kind: "predict",
        question: "A 2×2 Cholesky factor L has diagonal entries L₁₁ = 2 and L₂₂ = 3. What is the determinant |H| of H = LLᵀ?",
        options: [
          "6, multiplying diagonal L₁₁ × L₂₂ = 2 × 3 directly",
          "36, since det(L) = 6 and det(H) = det(LLᵀ) = det(L)²",
          "5, summing the lower-triangular diagonal entries 2 + 3",
        ],
        answer: 1,
        optionFeedback: [
          "6 is det(L), not det(H); remember H = L Lᵀ squares the determinant.",
          "Correct: |L| = 2×3 = 6, so |H| = |L|² = 36 (and log|H| = 2(log 2 + log 3)).",
          "Matrix trace sums the diagonal, whereas determinants multiply diagonal entries of triangular L.",
        ],
      },
      {
        kind: "misconception",
        question: "During optimization over λ, does QR of design matrix X need to be recomputed every time λ changes?",
        options: [
          "Yes—every row of X shifts whenever candidate λ updates",
          "Yes—penalty block Sλ sits directly inside QR triangle R",
          "No—X and R stay fixed as λ moves, so only Cholesky runs",
        ],
        answer: 2,
        optionFeedback: [
          "The data design matrix X stays fixed as λ varies; only Sλ moves.",
          "Penalty Sλ is added to RᵀR after QR finishes compressing X.",
          "Right: compressing n rows into p×p R once makes each λ step an O(p³) Cholesky rather than touching all n rows.",
        ],
      },
    ],
  },
  {
    id: "reml",
    title: "Optimize smoothing in log-λ space",
    lead: "Restricted Maximum Likelihood (REML) views the penalty as a Gaussian prior on curved coefficients—yielding a sharper minimum than GCV that resists noisy undersmoothing.",
    prerequisite: "You know how a single fixed-λ Cholesky solve computes β̂ and log|H|.",
    visual: {
      kind: "fit-explorer",
      title: "Trace the REML curve ℓᵣ across λ (click dots or 'Jump to auto λ*')",
      stateKey: "reml",
      criterion: "score",
      criterionLabel: "REML score",
      note: "The green vertical marker shows the continuous REML optimum found by L-BFGS-B.",
    },
    tryThis: [
      "Click 'Jump to auto λ*' to inspect the minimum of the smooth U-shaped REML valley.",
      "Compare λ = 10⁻³ (tiny penalty, flat noise-chasing fit) with the optimum—notice how decisively REML penalizes excessive freedom.",
    ],
    explanation: [
      {
        heading: "Seeing REML as a Gaussian prior + log-determinant tug-of-war",
        body: [
          "Instead of asking how out-of-sample error scales (GCV), REML reinterprets penalty λ βᵀSβ statistically: curved coefficient patterns follow a zero-mean Gaussian prior β ~ N(0, σ² Sλ⁻), where huge λ means tight prior precision pulling bends toward zero.",
          "Because null-space slopes/intercepts have zero penalty (flat improper prior with M_p zero eigenvalues), plain likelihood would underestimate noise variance σ̂². REML divides penalized deviance D_p = ||y − Xβ̂||² + β̂ᵀSλβ̂ by (n − M_p) fixed-effect degrees of freedom instead of n, and balances data fit against an automatic Occam's-razor determinant gap: ½ log|H| − ½ log|Sλ|₊ (where subscript '+' sums only positive nonzero eigenvalues of Sλ).",
        ],
      },
      {
        heading: "Why optimize ρ = log λ with L-BFGS-B",
        body: [
          "Exponentiating λ = e^ρ guarantees positive λ for any unconstrained real number ρ ∈ [−15, 25]. Using exact analytic gradients derived from our Cholesky byproducts, L-BFGS-B climbs smoothly to the bottom—retrying from a coarse grid only if an edge boundary is touched.",
        ],
      },
    ],
    equationReading: "REML balances penalized deviance D_p and estimated noise scale (with n − M_p correction) against the difference between log|H| and positive-eigenvalue penalty log|Sλ|₊.",
    equation: "\\ell_r(\\lambda) = \\frac{D_p}{2\\hat\\sigma^2} + \\frac{n-M_p}{2}\\log(2\\pi\\hat\\sigma^2) + \\tfrac{1}{2}\\log|H| - \\tfrac{1}{2}\\log|S_\\lambda|_+, \\qquad \\rho = \\log\\lambda",
    symbols: [
      { symbol: "ρ", meaning: "Log smoothing parameter so λ = e^ρ is always strictly positive." },
      { symbol: "D_p", meaning: "Penalized deviance RSS + β̂ᵀSλβ̂." },
      { symbol: "M_p", meaning: "Number of unpenalized null-space directions (fixed effects)." },
      { symbol: "log|H|", meaning: "Determinant cost of the combined data+penalty precision." },
      { symbol: "log|Sλ|₊", meaning: "Log determinant over positive penalty eigenvalues only (skipping zeros)." },
      { symbol: "ℓᵣ", meaning: "Restricted likelihood objective minimized to select λ." },
    ],
    workedExample: {
      title: "Why log|Sλ|₊ skips zeros, plus the envelope gradient",
      steps: [
        "Null-space eigenvectors have eigenvalue 0 inside Sλ, so taking log(0) would produce −∞. REML restricts the product |Sλ|₊ strictly to positive eigenvalues, counting M_p null directions separately.",
        "When optimizing ρ = log λ, the envelope theorem differentiates D_p cleanly right through β̂: ∂D_p / ∂ρⱼ = λⱼ β̂ᵀ Sⱼ β̂—no finite differences needed!",
      ],
    },
    code: "model = LinGAM(k=10, bs='cr', method='REML').fit(x, y)\nprint('REML lambda:', round(model.lam[0], 4))\nprint('REML score :', round(model.statistics_['score'], 4))",
    checks: [
      {
        kind: "predict",
        question: "Why does REML write log|Sλ|₊ (positive eigenvalues only) instead of ordinary log|Sλ|?",
        options: [
          "Null-space zero eigenvalues would make ordinary log|Sλ| = −∞",
          "Penalty matrices contain negative eigenvalues that must drop out",
          "Intercept columns take the largest penalty eigenvalue in log|Sλ|",
        ],
        answer: 0,
        optionFeedback: [
          "Right: constant/linear null-space directions give 0 eigenvalues in S, so log|Sλ|₊ sums strictly positive eigenvalues.",
          "Smooth penalties are positive semidefinite (≥ 0), never negative.",
          "Unpenalized intercepts contribute zero eigenvalues excluded by the '+' subscript.",
        ],
      },
      {
        kind: "misconception",
        question: "What advantage comes from passing ρ = log λ to L-BFGS-B instead of searching raw λ directly?",
        options: [
          "Log coordinates delete the penalty null space completely",
          "Every real ρ maps to positive λ = e^ρ in multiplicative steps",
          "Optimizing log λ forces training RSS down to exact zero",
        ],
        answer: 1,
        optionFeedback: [
          "Transformations change coordinates for λ rather than changing basis null spaces.",
          "Correct: exponentiating keeps λ > 0 automatically and explores 10⁻³ to 10³ evenly.",
          "REML balances smoothness against noise rather than forcing interpolation.",
        ],
      },
    ],
  },
  {
    id: "inference",
    title: "Turn factorization byproducts into inference",
    lead: "After choosing λ, the penalized system yields Bayesian posterior bands (Vp), frequentist sandwich bands (Ve), and Wood (2013) truncated pseudo-inverse p-values.",
    prerequisite: "You know confidence bands measure mean-curve uncertainty while prediction bands add observation noise.",
    visual: {
      kind: "inference",
      title: "Compare Bayesian Vp CI, Frequentist Ve CI, and Prediction bands",
      note: "Notice how Vp and Ve bands compare, and read both EDF and alternative reference EDF₁ in the metrics row.",
    },
    tryThis: [
      "Toggle 'Bayesian 95% CI (Vp)' vs. 'Frequentist 95% CI (Ve)': notice Bayesian Vp bands stay slightly wider where smoothing bias could occur!",
      "Switch to 'New-observation 95% PI' and compare EDF vs. EDF₁ (ref df) used in Wood's test.",
    ],
    explanation: [
      {
        heading: "Bayesian Vp vs. Frequentist sandwich Ve",
        body: [
          "In Wood's workflow, two coefficient covariances exist: the Bayesian posterior covariance V_p = H⁻¹ σ̂² treats the penalty as a Gaussian prior and delivers nominal 95% ACROSS-THE-FUNCTION coverage (accounting for both sampling variance AND smoothing bias averaged over x!).",
          "By contrast, the frequentist sandwich covariance V_e = H⁻¹ (RᵀR) H⁻¹ σ̂² captures only repeated-sampling jitter at fixed bias—often appearing slightly narrower and under-covering where a curve bends sharply under smoothing shrinkage.",
        ],
      },
      {
        heading: "How Wood (2013) tests a smooth term without blowing up tiny directions",
        body: [
          "To test whether smooth fⱼ(x) is flat zero, simply inverting V_{p,j} can blow up on near-zero heavily penalized eigenvectors! Instead, magli implements Wood (2013): project fitted values into QR factor Rⱼ (forming V_f = Rⱼ V_{p,j} Rⱼᵀ), form a rank-r truncated pseudo-inverse V_f^{r−} using alternative degrees of freedom edf₁ = 2·tr(F) − tr(F²) (where F = H⁻¹ RᵀR), and score T_r = f̂ⱼᵀ V_f^{r−} f̂ⱼ (using special mixture p-values for zero-null-space shrinkage/cyclic terms).",
          "Always read p-values alongside EDF, domain effect size, and residual plots—uncertainty intervals also treat selected λ as fixed.",
        ],
      },
    ],
    equationReading: "Posterior covariance V_p = H⁻¹σ̂² gives across-the-function bands; Wood's term test T_r applies a rank-EDF₁ truncated pseudo-inverse to projected fitted covariance V_f.",
    equation: "V_p = H^{-1}\\hat\\sigma^2, \\quad V_e = H^{-1}R^\\top R H^{-1}\\hat\\sigma^2, \\quad T_r = \\hat{\\mathbf f}_j^\\top V_{f,j}^{r-} \\hat{\\mathbf f}_j",
    symbols: [
      { symbol: "Vp", meaning: "Bayesian posterior covariance (uncertainty + smoothing bias coverage)." },
      { symbol: "Ve", meaning: "Frequentist sandwich covariance capturing repeated-sample variance." },
      { symbol: "EDF₁", meaning: "Alternative degrees of freedom 2·tr(F) − tr(F²) setting test truncation rank." },
      { symbol: "Tᵣ", meaning: "Wood (2013) truncated pseudo-inverse Wald-style term statistic." },
    ],
    workedExample: {
      title: "Why Wood truncates V_f instead of taking plain V_{p,j}⁻¹",
      steps: [
        "Some directions in smooth j are strongly shrunk by λ toward zero, leaving tiny eigenvalues in V_{p,j}.",
        "Plain V_{p,j}⁻¹ divides by near-zero numbers, magnifying noise fluctuations arbitrarily.",
        "Truncating eigendecomposition at fractional rank EDF₁ keeps well-estimated modes and safely interpolates boundary eigenvalues.",
      ],
    },
    code: "model = LinGAM(k=10, bs='cr').fit(x, y)\nci = model.confidence_intervals(x)\npi = model.prediction_intervals(x)\nprint('Vp shape:', model.statistics_['Vp'].shape)\nprint('p-values:', model.statistics_['p_values_per_term'])",
    checks: [
      {
        kind: "predict",
        question: "Why does mgcv / magli prefer Bayesian Vp over frequentist sandwich Ve for pointwise 95% curve confidence bands?",
        options: [
          "Frequentist Ve always computes negative variances on curved data",
          "Posterior Vp ignores sample size n when scaling standard error",
          "Bayesian Vp covers bias error for ~95% across-function bands",
        ],
        answer: 2,
        optionFeedback: [
          "Ve = H⁻¹ RᵀR H⁻¹ σ̂² is symmetric positive semidefinite—it just misses bias error.",
          "Vp scales directly by σ̂² = RSS / (n − EDF) and RᵀR inside H.",
          "Right: treating smoothing as Bayesian prior shrinkage accounts for both variance and expected bias across the smooth.",
        ],
      },
      {
        kind: "misconception",
        question: "A smooth term shows p = 2e-8 in model.summary(). What does that strictly tell you?",
        options: [
          "Guaranteed zero generalization error outside the training interval",
          "Strong evidence against fⱼ ≡ 0—still inspect residual diagnostics",
          "No residual plot checks are needed after seeing p < 0.001",
        ],
        answer: 1,
        optionFeedback: [
          "Tiny p-values do not guard against extrapolation or omitted variables.",
          "Correct: significance measures compatibility with flat zero, while diagnostics verify model assumptions.",
          "A term can look highly significant while residual plots reveal missing structure or heteroskedasticity.",
        ],
      },
    ],
  },
  {
    id: "diagnostics",
    title: "Read the summary, then check the residuals",
    lead: "Combine numerical summaries (R²adj, deviance explained, EDF vs. basis capacity) with visual checks before trusting any fit.",
    prerequisite: "You have followed basis selection, centering, Cholesky solves, REML, and inference.",
    visual: {
      kind: "diagnostics",
      title: "Inspect fit, 45° observed-vs-fitted, residuals, and intervals",
      note: "Switch views and look for diagonal tightness, featureless residuals, and sensible boundary uncertainty.",
    },
    tryThis: [
      "Open 'Observed versus fitted (45° diagonal)' to check symmetry around the dashed line y = ŷ.",
      "Compare 'Residuals versus fitted' and check EDF against the available capacity k − 1 = 9.",
    ],
    explanation: [
      {
        heading: "Summary scalars need visual context",
        body: [
          "model.summary() prints EDF, EDF₁, approximate F and p-values, deviance explained, adjusted R² (scaling RSS/(n−EDF) against TSS/(n−1)), and the REML score. A high R²adj can still hide curved bias or outliers!",
          "Always inspect observed-vs-fitted along the 45° diagonal AND residuals-vs-fitted: any remaining smile, wave, or widening fan warns that an important nonlinear effect or interaction is missing.",
        ],
      },
      {
        heading: "Capacity check: EDF vs. k − 1",
        body: [
          "After sum-to-zero centering removes 1 column, a k = 10 smooth has at most 9 degrees of freedom. If REML pushes EDF right up against k − 1 (say 8.8 out of 9), k may be bottlenecking real detail—try doubling k and refitting! Meanwhile, wide bands at the far edges remind you data are sparse there.",
        ],
      },
    ],
    equationReading: "Adjusted R² compares residual variance RSS/(n − EDF) against total variance TSS/(n − 1) so added EDF must earn its keep.",
    equation: "R^2_{\\text{adj}}=1-\\frac{\\operatorname{RSS}/(n-\\operatorname{EDF})}{\\operatorname{TSS}/(n-1)}",
    symbols: [
      { symbol: "n", meaning: "Number of training observations." },
      { symbol: "RSS", meaning: "Residual sum of squares Σ(yᵢ − ŷᵢ)²." },
      { symbol: "TSS", meaning: "Total sum of squares Σ(yᵢ − ȳ)² around the sample mean." },
      { symbol: "EDF", meaning: "Effective degrees of freedom consumed across the model." },
      { symbol: "R²adj", meaning: "Adjusted proportion of variance explained (always read alongside residuals)." },
    ],
    workedExample: {
      title: "Why pushing EDF near k − 1 triggers a refit",
      steps: [
        "Suppose k = 10 (max centered smooth EDF = 9) yields EDF = 8.92.",
        "The curve is pressing against its hard capacity ceiling—real bends may still be clipped.",
        "Refit with k = 20: if EDF jumps to 13 and REML improves, k = 10 was too tight; if EDF stays near 9, k = 10 was plenty!",
      ],
    },
    code: "model = LinGAM(k=10, bs='cr').fit(x, y)\nprint(model.summary())\nfig, ax = model.plot_diagnostics(x, y)",
    checks: [
      {
        kind: "predict",
        question: "You fit LinGAM(k=10, bs='cr') on 80 points and see term EDF = 8.9 out of k − 1 = 9.0 capacity. What is the best check next?",
        options: [
          "Shrink k down to 4 so consumed EDF decreases",
          "Trim boundary observations to boost adjusted R²",
          "Raise k (e.g. k = 20) and refit to check hidden curvature",
        ],
        answer: 2,
        optionFeedback: [
          "Cutting k further squeezes an already-saturated basis.",
          "Dropping real data hides valid boundary behavior without testing basis adequacy.",
          "Correct: EDF pressed against k − 1 warns that basis capacity may be limiting real curvature.",
        ],
      },
      {
        kind: "misconception",
        question: "Your smooth achieves R²adj = 0.96, so do you still need to check residuals versus fitted?",
        options: [
          "No—high R²adj guarantees zero missing nonlinear structure",
          "Only when consumed EDF turns out to be an exact integer",
          "Yes—residuals can still reveal waves, funnels, or outliers",
        ],
        answer: 2,
        optionFeedback: [
          "Even an R²adj = 0.96 straight line on strongly curved data leaves huge systematic U-shaped residuals.",
          "Penalized EDF is routinely fractional regardless of residual behavior.",
          "Right: global variance summaries cannot replace inspecting local residual structure.",
        ],
      },
    ],
  },
];
