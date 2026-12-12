export default [
  {
    id: "workflow",
    title: "The fitting workflow at a glance",
    lead: "Follow one noisy signal step by step through the Eilers & Marx P-spline pipeline—from formula string to diagnostics.",
    prerequisite: "Foundations introduced overfitting, local basis hills, scalar penalties, and stable matrix factorizations.",
    visual: {
      kind: "workflow",
      title: "Step through all six stages from formula to diagnostics",
      steps: [
        { label: "1 · Formula", title: "Declare the smooth", text: "s(0) tells magli to build a smooth spline curve along column 0 of X, paired with an unpenalized intercept column." },
        { label: "2 · Basis", title: "Evaluate local B-splines", text: "Uniform cubic B-splines turn x into local hills B₁(x)…B_K(x). Stacking them with the intercept creates design matrix X." },
        { label: "3 · Penalty", title: "Measure coefficient bending", text: "Second differences compare every triple of neighboring spline weights; penalty P leaves the intercept completely untaxed." },
        { label: "4 · Solve", title: "Balance fit and smoothness via SVD", text: "QR + augmented SVD minimizes squared errors plus βᵀPβ without ever squaring XᵀX." },
        { label: "5 · Select", title: "Score candidates with GCV", text: "Grid search checks candidate (K, λ) pairs, pricing effective degrees of freedom against RSS to pick the lowest GCV." },
        { label: "6 · Inspect", title: "Verify residuals and bands", text: "Residual scatter, observed-vs-fitted, and confidence/prediction bands confirm whether the fit earned trust." },
      ],
    },
    tryThis: [
      "Use Next step → to trace what object each stage hands to the next stage.",
      "Compare Stage 2 (K sets max flexibility) with Stage 3 (λ sets the bending tax).",
    ],
    explanation: [
      {
        heading: "One objective, two opposing forces",
        body: [
          "Every Gaussian smooth in magli.eilers balances two costs: how badly predictions miss the dots (||y − Xβ||²) and how sharply neighboring spline weights bend (βᵀPβ).",
          "In formula notation like s(0), magli builds K local B-spline hills for feature 0 and places an unpenalized intercept column in X. Because the intercept gets a zero block in P, shifting the entire dataset up or down by 1,000 never adds any smoothing penalty.",
        ],
      },
      {
        heading: "Capacity K vs. smoothing price λ",
        body: [
          "Think of K (n_splines) as how many keys your piano has, and λ as a tax on playing sharp jumps between adjacent keys. Grid search tests pairs of (K, λ), computes GCV for each fitted curve, and picks the best tradeoff.",
        ],
      },
    ],
    equationReading: "Pick coefficients β̂ that minimize data squared error ||y − Xβ||² plus total bending penalty βᵀPβ.",
    equation: "\\hat{\\boldsymbol\\beta}=\\arg\\min_{\\boldsymbol\\beta}\\left\\{\\|\\mathbf y-X\\boldsymbol\\beta\\|^2+\\boldsymbol\\beta^\\top P\\boldsymbol\\beta\\right\\}",
    symbols: [
      { symbol: "y", meaning: "Observed response vector (length n)." },
      { symbol: "X", meaning: "Design matrix holding B-spline hills plus the intercept column." },
      { symbol: "β", meaning: "Vector of basis weights plus baseline intercept." },
      { symbol: "||y − Xβ||²", meaning: "Residual sum of squares (RSS): squared distance between observations and predictions." },
      { symbol: "P", meaning: "Penalty matrix encoding λ and difference penalties (zero on the intercept)." },
      { symbol: "β̂", meaning: "Penalized coefficients achieving the lowest total objective." },
    ],
    workedExample: {
      title: "Why P leaves the intercept untaxed",
      steps: [
        "In magli.eilers, the spline weights come first and the intercept sits in the last column of X.",
        "If the spline weights are penalized by λ·D₂ᵀD₂ while the intercept has 0 penalty in P, adding +100 to every y only moves the intercept by +100—the smooth shape and penalty βᵀPβ stay completely unchanged.",
      ],
    },
    code: "from magli.eilers import LinGAM\n\nmodel = LinGAM(n_splines=10)\nmodel.gridsearch(x, y)\n\nprint('Selected K, lambda:', model.n_splines, model.lam)\nprint('GCV:', model.statistics_['GCV'])",
    checks: [
      {
        kind: "predict",
        question: "What is the separate role of K (n_splines) versus λ (lam) in Eilers & Marx smoothing?",
        options: [
          "K sets max available hills; λ taxes sharp curvature",
          "K measures observation noise while λ counts sample rows",
          "They are two parameter names controlling the same penalty",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: K supplies potential flexibility, while λ determines how strongly sharp jumps are penalized.",
          "Both are chosen knobs controlling spline flexibility, not noise measurements or row counts.",
          "Changing K alters the columns in X; changing λ keeps X fixed and scales penalty P.",
        ],
      },
      {
        kind: "misconception",
        question: "If every response value y increases by +50 (y_new = y + 50), what happens to the smoothing penalty βᵀPβ?",
        options: [
          "It increases by 50² because higher responses always look wigglier",
          "P zeroes out the intercept so level shifts pay zero penalty",
          "B-splines must scale upward by 50 to stay centered on data",
        ],
        answer: 1,
        optionFeedback: [
          "Vertical baseline shifts belong to the intercept, not to curvature.",
          "Right: P has a zero block for the intercept, so uniform level shifts pay zero penalty.",
          "The intercept absorbs constant offsets without forcing curved spline coefficients to change.",
        ],
      },
    ],
  },
  {
    id: "splines",
    title: "Build the B-spline design matrix",
    lead: "Uniform cubic B-splines overlap across evenly spaced knots, forming smooth local hills that sum to 1 everywhere inside the range.",
    prerequisite: "You know f(x) = Σ βⱼBⱼ(x) builds a curve from weighted local hills.",
    visual: {
      kind: "eilers-basis",
      title: "Toggle raw hills Bⱼ(x) vs. weighted contributions βⱼBⱼ(x)",
      note: "The full curve includes the learned intercept β₀ plus every weighted B-spline bump.",
    },
    tryThis: [
      "Keep 'Show weighted bumps' checked so negative weights show bumps dipping below 0 and adding up to the blue curve (alongside intercept β₀).",
      "Select B₂(x), drag its slider up and down, and uncheck 'Show weighted bumps' to compare the raw positive hill against its scaled version.",
    ],
    explanation: [
      {
        heading: "Why uniform cubic B-splines behave cleanly",
        body: [
          "magli.eilers rescales your input x smoothly onto evenly spaced knots. At order 4 (cubic degree 3), neighboring piecewise cubics join so cleanly at every knot that height, slope, and curvature (second derivative) never jump abruptly.",
          "Each B-spline Bⱼ(x) is positive across at most four adjacent knot intervals and zero everywhere else (local support). Better yet, at every point inside the knot domain, the hills always add up to 1 (partition of unity), and outside the range magli extends lines smoothly rather than exploding vertically.",
        ],
      },
      {
        heading: "How weights and the intercept build partial dependence",
        body: [
          "With raw Bⱼ(x) heights always between 0 and 1, negative parts of a fitted curve happen because weights βⱼ can be negative and because magli adds the global intercept β₀.",
          "Multiplying each column of basis matrix B by its learned weight βⱼ and summing produces the partial dependence curve f(x); adding β₀ matches the observed y scale.",
        ],
      },
    ],
    equationReading: "Each prediction is intercept β₀ plus the weighted sum of K local cubic B-splines whose raw heights always sum to 1.",
    equation: "\\hat y(x) = \\beta_0 + \\sum_{j=1}^{K}\\beta_j B_j(x), \\qquad \\sum_{j=1}^{K}B_j(x)=1",
    symbols: [
      { symbol: "β₀", meaning: "Unpenalized intercept adding the overall baseline height." },
      { symbol: "βⱼ", meaning: "Weight scaling the j-th local B-spline bump." },
      { symbol: "Bⱼ(x)", meaning: "j-th cubic B-spline hill, zero outside four neighboring intervals." },
      { symbol: "K", meaning: "Number of B-spline columns (n_splines)." },
      { symbol: "ΣBⱼ = 1", meaning: "Partition of unity: equal weights produce a perfectly flat constant." },
    ],
    workedExample: {
      title: "How Cox–de Boor builds a cubic hill in 4 simple steps",
      steps: [
        "Order 1 (degree 0): start with flat step boxes equal to 1 on a single knot interval and 0 elsewhere.",
        "Order 2 (degree 1): blend adjacent boxes with linear ramps to make triangle 'tents' spanning 2 intervals.",
        "Order 3 & 4 (quadratic → cubic): blend twice more; each round smooths corners until Order 4 gives C² continuous bells spanning 4 intervals.",
      ],
    },
    code: "from magli.eilers import LinGAM\n\nmodel = LinGAM(n_splines=10, lam=1.0).fit(x, y)\npartial_effect = model.partial_dependence(0, x)  # B @ beta_spline (without intercept)\nfull_pred = model.predict(x)                   # partial_effect + model.intercept_",
    checks: [
      {
        kind: "predict",
        question: "Every raw B-spline hill sits between 0 and 1. How does a B-spline GAM still predict y = −1.2 on the right side of the graph?",
        options: [
          "Negative y values automatically drop right-side spline hills",
          "Knot spacing stretches downward along y to match negative dots",
          "Negative weights βⱼ and intercept β₀ pull the curve below zero",
        ],
        answer: 2,
        optionFeedback: [
          "Raw Bⱼ(x) columns depend only on x and knots; weights βⱼ adjust their signs and amplitudes.",
          "Knots live along the horizontal x-axis, never shifted along y.",
          "Right: multiplying positive hills Bⱼ(x) by negative βⱼ (plus β₀) produces negative curves cleanly.",
        ],
      },
      {
        kind: "misconception",
        question: "At one specific point x = 0.4, roughly how many cubic B-spline hills are nonzero when K = 40?",
        options: [
          "At most 4 hills overlap at x, regardless of K",
          "All 40 hills stay nonzero across x to maintain smoothness",
          "Roughly half of all K spline columns remain active at once",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: cubic B-splines only span 4 knot intervals, giving sparse local support even when K is large.",
          "Global support happens with high-degree polynomials, not with B-splines.",
          "Local support depends on spline degree (4 active cubics at once), not K / 2.",
        ],
      },
    ],
  },
  {
    id: "penalty",
    title: "Charge for wiggliness with second differences",
    lead: "First differences measure local slope between neighbors; second differences measure how fast that slope bends.",
    prerequisite: "You saw in Foundations that scoring (βⱼ₋₁ − 2βⱼ + βⱼ₊₁)² penalizes spikes while leaving straight coefficient sequences free.",
    visual: {
      kind: "penalty",
      title: "Increase λ and watch both coefficients βⱼ and differences D₂β flatten",
      note: "Check the live βⱼ and D₂β readout below the slider as you move λ from 1e-3 to 100.",
    },
    tryThis: [
      "Start at λ = 1e-3 and read ||D₂β||² below the slider—coefficients jump up and down freely.",
      "Move the slider to λ = 100 and watch ||D₂β||² shrink near 0 while βⱼ settles onto a steady straight-line progression.",
    ],
    explanation: [
      {
        heading: "From slope (first difference) to curvature (second difference)",
        body: [
          "Why does βⱼ₋₁ − 2βⱼ + βⱼ₊₁ measure bending? Take first differences Δ¹βⱼ = βⱼ − βⱼ₋₁: that is the local 'step slope' between neighboring hill weights.",
          "Now take the difference between two adjacent slopes: Δ²βⱼ = Δ¹βⱼ₊₁ − Δ¹βⱼ = (βⱼ₊₁ − βⱼ) − (βⱼ − βⱼ₋₁) = βⱼ₋₁ − 2βⱼ + βⱼ₊₁! Whenever step slopes stay constant (a straight line), their change is zero.",
        ],
      },
      {
        heading: "Matrix shorthand: P = λ D₂ᵀD₂",
        body: [
          "Row j of difference matrix D₂ holds […, 1, −2, 1, …], so multiplying D₂β computes every second difference at once. Dotting D₂β with itself gives ||D₂β||² = βᵀD₂ᵀD₂β.",
          "Because constant and tilted linear sequences have D₂β = 0, they belong to the null space of D₂: cranking λ to 100 removes curvature while leaving linear slope untouched.",
        ],
      },
    ],
    equationReading: "D₂ computes the change-in-slope vector D₂β across every adjacent triple, and squaring and scaling by λ gives penalty P = λ D₂ᵀD₂.",
    equation: "P=\\lambda D_2^\\top D_2, \\qquad D_2\\boldsymbol\\beta=\\begin{bmatrix}\\beta_1-2\\beta_2+\\beta_3\\\\\\beta_2-2\\beta_3+\\beta_4\\\\\\vdots\\end{bmatrix}",
    symbols: [
      { symbol: "β", meaning: "Vector of spline basis weights [β₁, …, β_K]." },
      { symbol: "D₂", meaning: "(K−2)×K second-difference matrix applying [1, −2, 1] to triples." },
      { symbol: "D₂β", meaning: "Vector of slope changes; zero if β follows a straight ramp." },
      { symbol: "λ", meaning: "Nonnegative smoothing multiplier pricing curvature relative to RSS." },
      { symbol: "P", meaning: "Symmetric positive semidefinite penalty matrix added to XᵀX." },
    ],
    workedExample: {
      title: "Explicit 2-step curvature check on 4 weights [1, 3, 5, 10]",
      steps: [
        "First differences (slopes): Δ¹ = [3−1, 5−3, 10−5] = [2, 2, 5]. Notice the slope stays steady at +2 first, then jumps to +5!",
        "Second differences (slope changes): D₂β = [2−2, 5−2] = [0, 3]. Zero curvature on the straight start, +3 on the bend.",
        "Squared penalty norm ||D₂β||² = 0² + 3² = 9. Multiplying by λ = 2 gives cost 18.",
      ],
    },
    code: "import numpy as np\nfrom magli.eilers import LinGAM\n\nD2 = np.diff(np.eye(10), n=2, axis=0)  # shape (8, 10)\nP = lam * (D2.T @ D2)\nmodel = LinGAM(n_splines=10, lam=lam).fit(x, y)",
    checks: [
      {
        kind: "predict",
        question: "Four spline weights are [4, 6, 8, 5]. What are the two second differences D₂β?",
        options: [
          "[+2, −5], taking adjacent first differences directly",
          "[0, 0], because all four weights rise steadily overall",
          "[0, −5], second differences on [4,6,8] and [6,8,5]",
        ],
        answer: 2,
        optionFeedback: [
          "You computed two of the three first differences (+2, −3) rather than changes between slopes.",
          "The third weight rises by +2 while the fourth drops by −3, creating curvature at the second triple.",
          "Right: first triple [4, 6, 8] steps steadily (+2 each, Δ² = 0); second triple [6, 8, 5] turns from +2 to −3, giving Δ² = −5.",
        ],
      },
      {
        kind: "misconception",
        question: "Using a second-difference penalty (order 2), what shape does a smooth converge to as λ → ∞ on noisy curved data?",
        options: [
          "The fitted curve collapses toward a flat constant zero everywhere",
          "Curvature disappears, leaving only the best linear straight trend",
          "Weights stay curved at interior knots to follow local sample means",
        ],
        answer: 1,
        optionFeedback: [
          "Linear ramps [a + b·j] also satisfy D₂β = 0, so tilted trends survive huge λ.",
          "Correct: D₂ kills bends while charging nothing for straight-line coefficient progressions.",
          "Huge λ crushes any nonzero curvature D₂β toward zero.",
        ],
      },
    ],
  },
  {
    id: "svd",
    title: "Solve with data augmentation and SVD",
    lead: "Turn the smoothness penalty into extra 'pseudo-data' rows below X, compress X with QR, and solve cleanly with SVD.",
    prerequisite: "You know why stable solvers avoid explicitly forming XᵀX.",
    visual: {
      kind: "solver",
      title: "Step through all five stages of the augmented SVD solve",
      steps: [
        { key: "design", label: "1 · X", title: "Start with design matrix X", text: "X holds the intercept and B-spline columns evaluated at the n observations." },
        { key: "r", label: "2 · R (QR)", title: "Compress rows via QR", text: "X = QR shrinks an n×p tall table into a compact p×p upper triangle R without losing conditioning." },
        { key: "e_matrix", label: "3 · E (√P)", title: "Build penalty square root E", text: "Eigendecomposition factors P + √ε I = EᵀE so penalty βᵀPβ becomes ordinary squared length ||Eβ||²." },
        { key: "singular_values", label: "4 · σ (SVD)", title: "Take SVD of stacked [R; E]", text: "Singular values σ reveal strongly vs. weakly informed directions without ever squaring XᵀX." },
        { key: "coefficients", label: "5 · β̂", title: "Recover penalized β̂", text: "The single SVD operator yields β̂ and is reused directly for EDF, covariance, and intervals." },
      ],
    },
    tryThis: [
      "Click through Steps 1 → 5 (or use Next step →) to watch tall X compress into square R, stack with E, and produce singular values σ.",
      "Notice in Step 4 how small trailing singular values are safely stabilized instead of dividing by near-zero numbers.",
    ],
    explanation: [
      {
        heading: "Why stacking [X; E] equals RSS + penalty",
        body: [
          "Recall how Euclidean squared length splits across stacked blocks: || [X; E]β − [y; 0] ||² = ||Xβ − y||² + ||0 − Eβ||² = RSS + βᵀ(EᵀE)β!",
          "Choosing matrix E such that EᵀE = P + √ε I (a matrix square root from symmetric eigenvalues, with tiny √ε ridge guarding the flat constant null space) turns penalized regression into ordinary unpenalized least squares on stacked pseudo-observations.",
        ],
      },
      {
        heading: "Why QR → SVD beats inverting XᵀX + P",
        body: [
          "Since Qᵀ has perpendicular columns (no length distortion), ||y − Xβ||² splits cleanly into ||Qᵀy − Rβ||² plus leftover perpendicular noise that cannot depend on β. Stacking p×p R on top of E keeps the SVD problem tiny even when n is huge.",
          "From [R; E] = U Σ Vᵀ, taking top block U₁ (the rows aligned with R) gives β̂ = V Σ⁻¹ U₁ᵀ Qᵀ y—reused instantly to get EDF and intervals with zero extra inversions.",
        ],
      },
    ],
    equationReading: "Minimizing the stacked ordinary least-squares problem [X; E]β ≈ [y; 0] solves RSS + βᵀPβ directly via QR followed by SVD on [R; E].",
    equation: "\\begin{bmatrix}R\\\\E\\end{bmatrix}\\boldsymbol\\beta\\approx\\begin{bmatrix}Q^\\top\\mathbf y\\\\\\mathbf0\\end{bmatrix}, \\qquad E^\\top E=P+\\sqrt{\\varepsilon}I",
    symbols: [
      { symbol: "R", meaning: "Compact triangular factor from X = QR." },
      { symbol: "E", meaning: "Penalty matrix square root acting as pseudo-observation rows." },
      { symbol: "ε", meaning: "Floating-point machine epsilon; √ε guards zero eigenvalues safely." },
      { symbol: "σ", meaning: "Singular values of [R; E] measuring direction strength." },
    ],
    workedExample: {
      title: "Checking the stacked block-norm identity",
      steps: [
        "For one penalized single spline with P = λ D₂ᵀD₂, let E = √λ D₂ (no ridge needed conceptually).",
        "Stack rows r_data = y − Xβ and r_pen = 0 − √λ D₂β.",
        "Total squared length = ||r_data||² + ||r_pen||² = ||y − Xβ||² + λ ||D₂β||² = RSS + βᵀPβ — identically minimized!",
      ],
    },
    code: "model = LinGAM(n_splines=10, lam=1.0).fit(x, y)\nprint('Fitted coefficients:', model.coef_.round(3))\nprint('Effective degrees of freedom:', round(model.statistics_['edof'], 3))",
    checks: [
      {
        kind: "predict",
        question: "In the stacked system [R; E]β ≈ [Qᵀy; 0], why is the target vector below Qᵀy filled with zeros?",
        options: [
          "Observations below row n were all recorded at value zero",
          "Squared penalty rows become ||Eβ||² = βᵀ(EᵀE)β",
          "Padding zeros forces all fitted weights βⱼ to equal zero",
        ],
        answer: 1,
        optionFeedback: [
          "Rows E are synthetic penalty rows, not physical measurements of zero.",
          "Correct: zero target minus Eβ squares to ||Eβ||² = βᵀPβ, automatically adding the smoothness cost.",
          "Balancing against Qᵀy prevents β from collapsing to zero; only sharp bends get shrunk.",
        ],
      },
      {
        kind: "misconception",
        question: "Why does magli first compute X = QR before running SVD on [R; E]?",
        options: [
          "QR reduces n rows to p rows in R without squaring κ",
          "QR drops penalty E so the remaining matrix stays diagonal",
          "SVD only operates on square symmetric matrices of size p×p",
        ],
        answer: 0,
        optionFeedback: [
          "Right: orthogonal Q preserves distances cleanly, keeping the SVD tiny (only ~2p × p) when n is large.",
          "E is still stacked under R for SVD; QR only compresses the X block.",
          "SVD works on any shape, but pre-compressing n rows with QR saves huge memory and time.",
        ],
      },
    ],
  },
  {
    id: "gcv",
    title: "Use GCV to price unused complexity",
    lead: "Leave-one-out cross-validation tests every point as an unseen held-out test dot—and GCV approximates all n refits from one fit using EDF.",
    prerequisite: "You know training RSS drops even when overfitting, and that penalties pull EDF down below K.",
    visual: {
      kind: "fit-explorer",
      title: "Drag λ along the GCV U-curve (or click any dot / 'Jump to auto λ*')",
      stateKey: "fits",
      criterion: "gcv",
      criterionLabel: "GCV",
      filterK: true,
      note: "The green dashed vertical line marks the lowest GCV candidate auto λ*.",
    },
    tryThis: [
      "Click the leftmost dot (tiny λ): RSS is tiny, yet EDF is large so (n − γ·EDF)² shrinks and pushes GCV up.",
      "Click 'Jump to auto λ*' to sit right at the bottom of the U-curve, then try the rightmost dot where rising RSS ruins GCV.",
    ],
    explanation: [
      {
        heading: "What EDF = trace(H) really measures",
        body: [
          "Linear smoothers predict ŷ = Hy via an n×n influence ('hat') matrix H. Entry Hᵢᵢ = ∂ŷᵢ / ∂yᵢ measures self-leverage: how much pulling dot i up by 1 unit pulls its own prediction up.",
          "Summing all diagonal self-influences gives EDF = tr(H) (computed effortlessly from our SVD block as ||U₁||_F²!). A rigid line on 36 dots has average self-leverage 2/36, summing to EDF = 2; an unpenalized K=10 spline uses ~10.",
        ],
      },
      {
        heading: "From leave-one-out CV to GCV (why dividing by (n − γ·EDF)² works)",
        body: [
          "Holding out dot i, fitting on the remaining n−1 dots, and testing dot i amazingly scales the residual by 1 / (1 − Hᵢᵢ). Generalized Cross-Validation replaces individual leverages Hᵢᵢ with the average leverage EDF / n, yielding n·RSS / (n − γ·EDF)².",
          "Think of GCV as RSS divided by a shrinking fraction: lowering λ shrinks RSS in the numerator while pushing γ·EDF up to shrink the denominator. Only complexity that cuts RSS faster than the denominator shrinks wins! Note that GCV scales with y's squared units—compare GCV only on the same response vector.",
        ],
      },
    ],
    equationReading: "Multiply n by RSS(λ), then divide by the square of remaining degrees of freedom (n − γ·EDF); lower GCV marks the best fit-vs-flexibility balance.",
    equation: "\\operatorname{GCV}(\\lambda)=\\frac{n\\,\\operatorname{RSS}(\\lambda)}{[n-\\gamma\\operatorname{EDF}(\\lambda)]^2}, \\qquad \\operatorname{EDF}=\\operatorname{tr}(H)=\\|U_1\\|_F^2",
    symbols: [
      { symbol: "n", meaning: "Number of observations." },
      { symbol: "RSS(λ)", meaning: "Training residual sum of squares at smoothing strength λ." },
      { symbol: "EDF(λ)", meaning: "Effective degrees of freedom tr(H): how much flexibility λ leaves active." },
      { symbol: "γ", meaning: "Overfit guard multiplier (Eilers & Marx defaults to 1.4)." },
      { symbol: "GCV", meaning: "Generalized Cross-Validation score minimized to pick λ." },
    ],
    workedExample: {
      title: "Why a tiny RSS drop can still LOSE on GCV",
      steps: [
        "Take n = 36, γ = 1.4. Suppose Candidate A has RSS = 1.00 and EDF = 5: denominator is (36 − 7)² = 841, so GCV = 36 / 841 = 0.0428.",
        "Candidate B drops λ so RSS inches down 1% to 0.99, while EDF jumps to 9: denominator shrinks to (36 − 12.6)² = 547.6!",
        "Now GCV = (36 × 0.99) / 547.6 = 0.0651 — MUCH worse! The extra 4 EDF did not earn their keep.",
      ],
    },
    code: "model = LinGAM(n_splines=10, lam=1.0).fit(x, y)\nstats = model.statistics_\nprint('RSS:', stats['rss'], 'EDF:', stats['edof'], 'GCV:', stats['GCV'])",
    checks: [
      {
        kind: "predict",
        question: "Lower λ cuts RSS by 1% while EDF rises from 3 to 9. In GCV = n·RSS / (n − γ·EDF)², what can happen?",
        options: [
          "GCV stays fixed because λ never appears directly inside RSS",
          "GCV must decrease whenever training RSS in the numerator falls",
          "GCV can rise as shrinking (n − γ·EDF)² outweighs 1% RSS savings",
        ],
        answer: 2,
        optionFeedback: [
          "Both RSS and EDF inside GCV depend strongly on λ even with fixed K.",
          "RSS is only the numerator; GCV explicitly divides by remaining degrees of freedom squared.",
          "Right: extra EDF shrinks the denominator, penalizing added bends unless they deliver a substantial RSS improvement.",
        ],
      },
      {
        kind: "misconception",
        question: "Dataset 1 measures temperatures in °C (best GCV = 0.4). Dataset 2 measures house prices in dollars (best GCV = 400). Which model fits better?",
        options: [
          "Dataset 1, because 0.4 is 1,000 times smaller than 400",
          "Dataset 2, because larger y variance always shows a harder fit",
          "Neither—GCV scales with y² units so scores cannot compare across responses",
        ],
        answer: 2,
        optionFeedback: [
          "Multiplying y by 10 multiplies RSS and GCV by 100 without changing the fit quality at all!",
          "Bigger units raise GCV regardless of fit quality, so size never implies a better or harder fit.",
          "Correct: GCV only ranks candidate models fitted to the exact same observed response vector y.",
        ],
      },
    ],
  },
  {
    id: "grid-search",
    title: "Search the candidate grid efficiently",
    lead: "Grid search evaluates combinations of basis size K and penalty λ transparently—reusing matrix work across λ for each K.",
    prerequisite: "You know GCV picks the winning λ at fixed K, and now want to choose both K and λ.",
    visual: {
      kind: "grid-search",
      title: "Click any (K, λ) cell in the table to inspect its curve and metrics",
      note: "Each row shares one K (one basis build); columns sweep λ from tiny (right/left depending on order) to large.",
    },
    tryThis: [
      "Look across Row K = 6 vs. Row K = 14 at the same column λ = 1e-2: notice K = 6 caps EDF even when λ is tiny.",
      "Click the coral-bordered optimum cell and compare its GCV against its immediate neighbors.",
    ],
    explanation: [
      {
        heading: "Two-phase caching: why grouping by K makes grid search fast",
        body: [
          "Grid search builds a finite table of pairs (K, λ). Notice that the basis matrix B(K) depends only on K, never on λ! So for each candidate row K, magli builds X and computes its QR factor R_K once.",
          "Across all λ values in that row, grid search only solves a tiny m × m Cholesky step on R_KᵀR_K + λS (factoring a symmetric matrix H into lower-triangle L so H = LLᵀ—covered in depth in Wood too). No giant n-row basis rebuilds are repeated!",
        ],
      },
      {
        heading: "Reading warnings on the grid",
        body: [
          "Because every score sits visibly in the grid, you can spot trouble right away: if the winner sits pressed against the smallest or largest λ edge, widen your λ range; if every row keeps dropping GCV as K rises, add larger K candidates.",
        ],
      },
    ],
    equationReading: "Try every (K, λ) pair in the finite grid 𝒢 and return whichever pair achieves the lowest GCV score.",
    equation: "(K^*,\\lambda^*)=\\arg\\min_{(K,\\lambda)\\in\\mathcal G}\\operatorname{GCV}(K,\\lambda)",
    symbols: [
      { symbol: "𝒢", meaning: "Finite 2D grid of candidate basis counts K and smoothing weights λ." },
      { symbol: "K*", meaning: "Selected basis dimension." },
      { symbol: "λ*", meaning: "Selected smoothing penalty." },
      { symbol: "Cholesky", meaning: "Triangular square root LLᵀ of tiny m×m matrix R_KᵀR_K + λS used for fast λ sweeps." },
    ],
    workedExample: {
      title: "Counting how much work K-caching saves on a 3×6 grid",
      steps: [
        "Our dashboard grid tests 3 K values × 6 λ values = 18 models on n = 36 rows.",
        "Building B and factoring QR only happens 3 times (once per row K) instead of 18 times.",
        "Each λ sweep then solves a compact (K+1)×(K+1) Cholesky system before computing GCV.",
      ],
    },
    code: "model = LinGAM()\nmodel.gridsearch(\n    x, y,\n    n_splines=np.array([6, 10, 14]),\n    lam=np.logspace(-3, 2, 6),\n)\nprint('Winning K, lam:', model.n_splines, model.lam)",
    checks: [
      {
        kind: "predict",
        question: "You test 4 basis sizes K and 20 penalties λ (80 pairs total). If you cache B_K and QR per K, how many times is QR computed?",
        options: [
          "4 times (reused across all 20 λ values)",
          "80 times (rebuilt for every grid pair)",
          "20 times (once per λ, reused across K)",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: the basis X depends only on K, so R_K and Q_Kᵀy stay identical across every λ in that row.",
          "Without caching by K you would redo QR 80 times; caching avoids the 20× repeat.",
          "Changing K changes the number of columns in X, so QR cannot be shared across different K values.",
        ],
      },
      {
        kind: "misconception",
        question: "Your gridsearch selects K = 14 (the largest K in your grid) and λ = 10⁻³ (the smallest λ). What is the smartest next step?",
        options: [
          "Nothing—a grid boundary winner guarantees the global optimum",
          "Widen the grid to bigger K and smaller λ to check if GCV drops further",
          "Turn off gridsearch and force λ = 1000 so EDF stays smaller",
        ],
        answer: 1,
        optionFeedback: [
          "A boundary winner often means the true GCV valley sits beyond the edge you searched.",
          "Right: checking just past a boundary optimum confirms whether you hit an artificial limit.",
          "Forcing large λ ignores the data's signal toward less smoothing.",
        ],
      },
    ],
  },
  {
    id: "constraints",
    title: "Add shape knowledge and observation weights",
    lead: "Enforce domain shape rules (like always rising or convex) via active-set penalties, and down-weight corrupted outliers with wᵢ.",
    prerequisite: "You know how the penalized objective balances squared residuals against βᵀPβ.",
    visual: {
      kind: "constraints",
      title: "Switch between monotonic shape constraints and outlier weighting",
      note: "In the outlier demo, orange filled dots mark the 4 corrupted observations receiving tiny weights.",
    },
    tryThis: [
      "Select 'Monotonic shape penalty' and toggle between Ordinary fit and Constrained fit to watch the downward dip vanish.",
      "Switch to 'Outlier observation weights' and toggle Ordinary vs. Weighted to watch the curve ignore the 4 orange outliers.",
    ],
    explanation: [
      {
        heading: "Observation weights via W^{1/2} row scaling",
        body: [
          "Sometimes you know measurement i is noisy or an outlier, so its residual gets a weight wᵢ ≥ 0 in Σ wᵢ(yᵢ − xᵢᵀβ)². Setting wᵢ near zero makes that point's error count very little.",
          "Implementation trick: scaling row i of X and y by √wᵢ (forming X̃ = W^{1/2}X and ỹ = W^{1/2}y) drops weights straight into the exact same augmented SVD solver with zero new solver architecture!",
        ],
      },
      {
        heading: "Active-set shape constraints C(β)",
        body: [
          "For monotonicity (mono_inc: βⱼ ≥ βⱼ₋₁) or convexity (second differences ≥ 0), an additional active-set matrix C(β) charges a heavy extra tax ONLY on violated differences. Because fixing one violation can nudge a neighbor into violating, magli updates which violations are active and solves iteratively until no violated pair changes.",
          "Use shape constraints only from genuine physics or domain guarantees—never merely to tidy up noisy curves.",
        ],
      },
    ],
    equationReading: "Minimize weighted squared errors plus usual smoothness βᵀPβ plus active-set shape penalty βᵀC(β)β on violated directions.",
    equation: "\\sum_{i=1}^{n}w_i(y_i-\\mathbf x_i^\\top\\boldsymbol\\beta)^2+\\boldsymbol\\beta^\\top P\\boldsymbol\\beta + \\boldsymbol\\beta^\\top C(\\boldsymbol\\beta)\\boldsymbol\\beta",
    symbols: [
      { symbol: "wᵢ", meaning: "Nonnegative reliability weight multiplying observation i's squared residual." },
      { symbol: "xᵢ", meaning: "Row i of design matrix X." },
      { symbol: "yᵢ", meaning: "Observed response for row i." },
      { symbol: "β", meaning: "Spline and intercept coefficient vector." },
      { symbol: "P", meaning: "Standard smoothness penalty (always present)." },
      { symbol: "C(β)", meaning: "Asymmetric active-set penalty charging only violated shape steps." },
    ],
    workedExample: {
      title: "How the active-set loop enforces mono_inc",
      steps: [
        "1. Solve the smooth fit without C(β). Inspect first differences Δ¹βⱼ = βⱼ − βⱼ₋₁.",
        "2. Set flag vⱼ = 1 wherever Δ¹βⱼ < 0 (downward step!) and vⱼ = 0 where Δ¹βⱼ ≥ 0; assemble C(β) = λ_con D₁ᵀ diag(v) D₁ + λ_L2 I.",
        "3. Re-solve with P + C(β) and repeat until the active violation set v stops changing.",
      ],
    },
    code: "constrained = LinGAM(n_splines=10, constraint='mono_inc').fit(x, y)\nweighted = LinGAM(n_splines=10, lam=1.0).fit(x, y, weights=w)",
    checks: [
      {
        kind: "predict",
        question: "While solving with constraint='mono_inc', all adjacent spline differences satisfy βⱼ − βⱼ₋₁ ≥ 0. What does C(β) charge on those pairs?",
        options: [
          "It doubles smoothness penalty P on compliant spline steps",
          "It deletes all compliant basis columns from design matrix X",
          "Zero violation cost—only smoothness penalty P remains active",
        ],
        answer: 2,
        optionFeedback: [
          "Non-violated pairs have vⱼ = 0, leaving C(β) inactive on them.",
          "All columns stay in X; active-set flags turn the constraint penalty off on compliant steps.",
          "Right: active-set C(β) switches on only where differences violate the required sign.",
        ],
      },
      {
        kind: "misconception",
        question: "Setting weight w₇ = 0.01 on an outlier has what effect during fitting?",
        options: [
          "Zeroes out its pull: its residual counts 100× less in the objective",
          "Deletes column 7 of the B-spline matrix X from the smooth term",
          "Forces predicted value ŷ₇ to track outlier y₇ almost identically",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: multiplying its squared residual by 0.01 keeps trustworthy neighbors in control.",
          "Weights scale row i (one observation), not basis columns.",
          "Giving an outlier tiny weight lets the curve ignore it rather than chasing it.",
        ],
      },
    ],
  },
  {
    id: "tensor-products",
    title: "Model 2D interactions with tensor products te()",
    lead: "When the effect of x₁ depends on the value of x₂, an additive sum s(x₁) + s(x₂) falls short—tensor products build true 2D hills.",
    prerequisite: "You know how a 1D basis B₁(x₁) builds curves along one axis and uses a penalty matrix P₁.",
    visual: {
      kind: "tensor-heatmap",
      title: "Compare additive s(0)+s(1) vs. tensor te(0,1) on a 2D interaction surface",
      note: "Switch between the tensor model, the additive-only model, and the true surface.",
    },
    tryThis: [
      "Compare 'True interaction surface' (twisted saddle) with 'Additive only s(x₁) + s(x₂)': additive fits miss the diagonal twist!",
      "Switch to 'Tensor product te(x₁, x₂)' and compare Tensor GCV against Additive GCV in the metrics row.",
    ],
    explanation: [
      {
        heading: "Why s(x₁) + s(x₂) cannot twist diagonally",
        body: [
          "An additive model f₁(x₁) + f₂(x₂) assumes shifting x₁ changes predictions the exact same way regardless of whether x₂ is small or large. Graphically, slices across x₁ stay parallel copies shifted up or down.",
          "Real interactions break parallel slices—for instance when soil moisture helps crop yield strongly only at warm temperatures. A tensor product te(0, 1) pairs every basis hill of x₁ with every basis hill of x₂ (K₁ × K₂ local 2D bumps!) via row-wise Kronecker product.",
        ],
      },
      {
        heading: "Separate penalties along each axis (anisotropic smoothing)",
        body: [
          "Because x₁ and x₂ may live on totally different scales (degrees vs. meters) with different smoothness needs, te(0, 1) keeps TWO penalties: λ₁ smooths rows along x₁ while λ₂ smooths columns along x₂.",
          "That avoids assuming equal wiggliness in both directions while keeping the augmented SVD / GCV machinery intact.",
        ],
      },
    ],
    equationReading: "Each 2D tensor basis function multiplies hill j of x₁ by hill l of x₂, while separate penalties λ₁ and λ₂ control smoothness in each coordinate.",
    equation: "f(x_1, x_2) = \\sum_{j=1}^{K_1}\\sum_{l=1}^{K_2} \\beta_{j,l}\\, B^{(1)}_j(x_1) B^{(2)}_l(x_2), \\qquad P = \\lambda_1 (P_1 \\otimes I) + \\lambda_2 (I \\otimes P_2)",
    symbols: [
      { symbol: "B⁽¹⁾⊙B⁽²⁾", meaning: "Row-wise Kronecker product forming K₁×K₂ pairwise 2D hills." },
      { symbol: "P₁ ⊗ I", meaning: "Applies x₁'s smoothness penalty separately across every x₂ slice." },
      { symbol: "I ⊗ P₂", meaning: "Applies x₂'s smoothness penalty separately across every x₁ slice." },
      { symbol: "λ₁, λ₂", meaning: "Separate smoothing strengths allowing different curvature along x₁ and x₂." },
    ],
    workedExample: {
      title: "Why additive slices cannot represent x₁ · x₂",
      steps: [
        "Try fitting f(x₁, x₂) = x₁·x₂ with f₁(x₁) + f₂(x₂). Look at the cross-difference f(1,1) − f(1,0) − f(0,1) + f(0,0).",
        "On any additive sum f₁+f₂, all parts cancel to 0! Yet for x₁·x₂ it equals 1 − 0 − 0 + 0 = 1.",
        "Only paired products Bⱼ(x₁)·Bₗ(x₂) can create that nonzero diagonal twist.",
      ],
    },
    code: "from magli.eilers import GAMCore\n\nadd = GAMCore('s(0, n_splines=6) + s(1, n_splines=6)').gridsearch(X2, y2)\nten = GAMCore('te(0, 1, n_splines=6)').gridsearch(X2, y2)\nprint('Additive GCV:', round(add.statistics_['GCV'], 4))\nprint('Tensor GCV  :', round(ten.statistics_['GCV'], 4))",
    checks: [
      {
        kind: "predict",
        question: "If feature 1 uses K₁ = 6 splines and feature 2 uses K₂ = 5 splines, how many tensor basis columns does te(0, 1) build?",
        options: [
          "6 + 5 = 11 columns, matching an additive smooth sum",
          "30 columns (6 × 5 pairwise 2D hills)",
          "6 columns, taking whichever spline count K is larger",
        ],
        answer: 1,
        optionFeedback: [
          "6 + 5 = 11 is the additive model s(0) + s(1); tensor products pair every combination.",
          "Correct: every hill j from x₁ multiplies every hill l from x₂, yielding 6 × 5 = 30 2D basis tiles.",
          "You need all pairwise products, not just one feature's basis count.",
        ],
      },
      {
        kind: "misconception",
        question: "Why does te(0, 1) keep separate λ₁ and λ₂ penalties instead of one shared isotropic penalty?",
        options: [
          "x₁ and x₂ often carry distinct units and smoothness scales",
          "Using two λ parameters cancels diagonal interaction terms",
          "Kronecker products mathematically require equal λ values",
        ],
        answer: 0,
        optionFeedback: [
          "Right: temperature vs. distance don't share scales, so independent λ₁, λ₂ handle uneven smoothness cleanly.",
          "Separate λ values scale each axis independently rather than killing interactions.",
          "You could sum with equal λ, yet separate λ₁ and λ₂ handle different predictor scales far better.",
        ],
      },
    ],
  },
  {
    id: "diagnostics",
    title: "Finish by interrogating the fitted model",
    lead: "Selecting λ* is only half the job—check observed-vs-fitted, residuals, capacity EDF vs. K, and both uncertainty bands.",
    prerequisite: "You have seen how the Eilers & Marx pipeline selects (K*, λ*) by minimizing GCV.",
    visual: {
      kind: "diagnostics",
      title: "Switch across fit, 45° diagonal, residual check, confidence band, and prediction band",
      note: "Compare narrow mean confidence intervals with wider new-observation prediction intervals.",
    },
    tryThis: [
      "Choose 'Observed versus fitted (45° diagonal)' to see points hugging the diagonal y = ŷ.",
      "Compare 'Residuals versus fitted' (random horizontal band around 0) and toggle Mean CI vs. Prediction interval.",
    ],
    explanation: [
      {
        heading: "Checking residuals and the 45° diagonal",
        body: [
          "Observed-versus-fitted points should scatter evenly along the 45° diagonal line y = ŷ. Meanwhile, residuals versus fitted should look like featureless static around zero—any curved wave or funnel warns that either K was too small or noise variance changes with x.",
          "Always compare EDF against your chosen basis count K: if EDF crowds right near K, give the basis more knots and re-search.",
        ],
      },
      {
        heading: "Why prediction intervals are wider than confidence intervals",
        body: [
          "Estimated residual variance σ̂² = RSS / (n − EDF) scales the SVD operator into coefficient covariance Cov(β̂) = B_solve B_solveᵀ σ̂². From there, Var(f̂(x*)) = x*ᵀ Cov(β̂) x* gives uncertainty about the TRUE MEAN curve f(x*) (confidence band).",
          "Predicting a BRAND-NEW single observation adds fresh measurement scatter σ̂² on top of mean-curve uncertainty, widening the prediction band everywhere—especially at sparse boundaries.",
        ],
      },
    ],
    equationReading: "A new observation's uncertainty equals uncertainty in the estimated mean curve Var(f̂(x)) plus fresh observation noise variance σ̂².",
    equation: "\\operatorname{Var}(y_{\\text{new}}\\mid x)=\\operatorname{Var}(\\hat f(x))+\\hat\\sigma^2, \\qquad \\hat\\sigma^2 = \\frac{\\operatorname{RSS}}{n - \\operatorname{EDF}}",
    symbols: [
      { symbol: "x", meaning: "Input predictor value where we evaluate the curve." },
      { symbol: "y_new", meaning: "A fresh future observation drawn at input x." },
      { symbol: "Var(f̂)", meaning: "Mean-curve uncertainty: x*ᵀ Cov(β̂) x*." },
      { symbol: "σ̂²", meaning: "Estimated noise variance added for new-observation prediction bands." },
      { symbol: "EDF vs K", meaning: "Capacity check: near-saturation suggests trying larger K." },
    ],
    workedExample: {
      title: "Building the 95% bands from Cov(β̂) and t-quantiles",
      steps: [
        "Scale noise: σ̂² = RSS / (n − EDF). Coefficient covariance: Cov(β̂) = B_solve B_solveᵀ σ̂².",
        "Confidence band at x*: f̂(x*) ± t_{0.975, n−EDF} √(x*ᵀ Cov(β̂) x*).",
        "Prediction band at x*: swap √(Var(f̂)) for √(Var(f̂) + σ̂²)—so it stays wider even if n → ∞.",
      ],
    },
    code: "model = LinGAM(n_splines=10).gridsearch(x, y)\nci = model.confidence_intervals(x)\npi = model.prediction_intervals(x)\nprint(model.summary())",
    checks: [
      {
        kind: "predict",
        question: "Suppose we collect 10,000 more observations so mean-curve uncertainty Var(f̂) shrinks almost to zero. What happens to the 95% prediction interval?",
        options: [
          "It shrinks toward zero right along with the mean confidence band",
          "It stays roughly ±2σ̂ wide due to fresh future measurement noise",
          "It collapses strictly narrower than the mean confidence interval",
        ],
        answer: 1,
        optionFeedback: [
          "Only the confidence interval for the mean shrinks toward zero; new data dots still scatter around the mean.",
          "Right: Var(y_new) = Var(f̂) + σ̂² never drops below the irreducible observation noise σ̂².",
          "Adding a positive variance σ̂² guarantees prediction intervals stay at least as wide as confidence intervals.",
        ],
      },
      {
        kind: "misconception",
        question: "A residual-versus-fitted plot reveals a clear U-shape curve even though overall GCV picked λ*. What does that pattern warn about?",
        options: [
          "Random Gaussian noise always settles into a clean parabolic curve",
          "Removing the intercept makes curved residuals shift up above zero",
          "The chosen basis or constraint missed remaining nonlinear structure",
        ],
        answer: 2,
        optionFeedback: [
          "Pure white noise scatters without clear curvature.",
          "Removing the intercept shifts residuals vertically rather than curing a curved trend.",
          "Correct: systematic curves in residuals signal underfitting, too small a K, or an overly restrictive constraint.",
        ],
      },
    ],
  },
];
