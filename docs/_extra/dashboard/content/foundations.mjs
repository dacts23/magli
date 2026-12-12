export default [
  {
    id: "data",
    title: "Start with observations: signal, noise, and residuals",
    lead: "A model is simply a rule that turns an input x into a predicted number ŷ. Residuals measure what that rule still missed.",
    prerequisite: "Only a scatterplot. Each gray dot is one measured pair: horizontal input x and vertical response y.",
    visual: {
      kind: "mean-model",
      title: "The simplest baseline rule: always predict the average response",
      note: "Each dashed vertical line from the horizontal bar to a dot is one residual gap.",
    },
    tryThis: [
      "Check 'Show residual gaps' to draw the vertical miss from the flat average line to every dot.",
      "Notice how dots on the left sit mostly above the line while middle/right dots dip below it.",
    ],
    explanation: [
      {
        heading: "What a model and signal vs. noise actually mean",
        body: [
          "Suppose you measure how bright a lamp looks (y) at different distances (x). In real data, measurements bounce around an underlying pattern because of measurement error or hidden factors. The smooth underlying trend is the signal; the random bounce around it is the noise.",
          "A mathematical model is just a guessing rule: you hand it an input xᵢ (for row i of your table), and it hands back a prediction ŷᵢ (spoken 'y-hat', meaning guessed y). Our flat starter rule ignores x completely and predicts the average ȳ ('y-bar') for every row.",
        ],
      },
      {
        heading: "Reading residuals without getting tripped up by signs",
        body: [
          "The residual rᵢ is defined strictly as observed minus predicted: rᵢ = yᵢ − ŷᵢ. When a dot sits above the line, rᵢ is positive (the model guessed too low). When a dot sits below the line, rᵢ is negative (the model guessed too high).",
          "Predicting the average is a useful benchmark, not a finished model: the residual bars stay huge because the flat line refuses to follow the wave in the dots.",
        ],
      },
    ],
    equationReading: "For row i, predict the sample average ȳ, then subtract that prediction from the observed value yᵢ to get the residual rᵢ.",
    equation: "\\hat y_i = \\bar y, \\qquad r_i = y_i - \\hat y_i",
    symbols: [
      { symbol: "i", meaning: "The row index (observation 1, 2, …, n) in your table." },
      { symbol: "yᵢ", meaning: "The actual observed response measured for row i." },
      { symbol: "ŷᵢ", meaning: "('y-hat') The number our model predicts for row i." },
      { symbol: "ȳ", meaning: "('y-bar') The single average of all observed y values." },
      { symbol: "rᵢ", meaning: "The residual (yᵢ − ŷᵢ): what the prediction missed." },
    ],
    workedExample: {
      title: "Worked arithmetic on 3 tiny measurements",
      steps: [
        "Suppose we observe y = [2, 4, 9] at three inputs. Their average is ȳ = (2 + 4 + 9) / 3 = 5.",
        "Using the flat baseline rule ŷᵢ = 5 for every dot, the three residuals are r₁ = 2 − 5 = −3, r₂ = 4 − 5 = −1, and r₃ = 9 − 5 = +4.",
        "Notice a trap: adding raw residuals gives (−3) + (−1) + (+4) = 0, even though none of the dots sit on the line!",
      ],
    },
    code: "import numpy as np\n\nbaseline = np.mean(y)\nprediction = np.full(len(y), baseline)\nresidual = y - prediction\nprint('First five residuals:', residual[:5].round(3))",
    checks: [
      {
        kind: "predict",
        question: "An observation has actual value y = 4.2 and the model predicts ŷ = 5.0. What is its residual r = y − ŷ?",
        options: [
          "+0.8, because the prediction is higher than y",
          "−0.8, because observed y minus predicted ŷ is negative",
          "0.8, because residuals represent unsigned positive distances",
        ],
        answer: 1,
        optionFeedback: [
          "Subtracting predicted minus observed flips the sign. Keep observed − predicted so negative always means the model over-predicted.",
          "Right: 4.2 − 5.0 = −0.8. The negative sign tells you the real dot sits 0.8 units below the model's guess.",
          "Residuals keep their sign so you can tell over-predictions from under-predictions; squaring happens in the next step.",
        ],
      },
      {
        kind: "misconception",
        question: "If a model predicts the sample mean ȳ for every point, what is true about the sum of the raw residuals Σ(yᵢ − ȳ)?",
        options: [
          "It stays positive whenever points scatter far from ȳ",
          "It is zero only if every single dot lands on the line",
          "It equals zero even when every dot misses the line",
        ],
        answer: 2,
        optionFeedback: [
          "Points below ȳ have negative residuals that pull the sum down just as much as upper points pull it up.",
          "Every dot on the line gives zero, but scattered points above and below the mean also cancel to zero.",
          "Exactly: by definition of the average, positive and negative misses cancel completely—which is why we cannot score a model by adding raw residuals.",
        ],
      },
    ],
  },
  {
    id: "regression",
    title: "Regression is choosing a line (and why we square errors)",
    lead: "Move two knobs—intercept and slope—and score every line with one fair number: the sum of squared residuals (RSS).",
    prerequisite: "You know that a residual rᵢ = yᵢ − ŷᵢ can be positive or negative depending on which side of the line a dot sits.",
    visual: {
      kind: "regression",
      title: "Drag the intercept and slope, then compare against the optimal line",
      note: "Try matching the best RSS by hand first, then click 'Use least-squares coefficients'.",
    },
    tryThis: [
      "Set both β₀ and β₁ to 0 and watch RSS climb above 15.",
      "Nudge slope β₁ negative and positive to watch RSS drop toward a minimum, then click 'Use least-squares coefficients'.",
    ],
    explanation: [
      {
        heading: "Why squaring fixes cancellation AND punishes big misses",
        body: [
          "Think of a dartboard: missing 3 cm high (+3) and 3 cm low (−3) averages to 0 miss, even though neither dart hit the bullseye. If you summed raw residuals, a terrible tilted line could still score zero by missing equally high on the left and low on the right.",
          "Squaring each residual solves two problems at once: (−3)² = +9 and (+3)² = +9 both count as positive costs, and missing twice as far costs four times as much (4² = 16 vs. 2² = 4), so outliers cannot hide.",
        ],
      },
      {
        heading: "What intercept, slope, Σ, and least squares mean",
        body: [
          "A line rule ŷᵢ = β₀ + β₁xᵢ has two knobs: the intercept β₀ sets the starting height at x = 0, and the slope β₁ sets how much ŷ rises per 1-unit step in x. The symbol Σ ('sigma') simply means 'add up every item from row 1 to row n'.",
          "Adding all squared residuals gives RSS (Residual Sum of Squares). Ordinary least squares finds the unique pair (β₀, β₁) that makes RSS as tiny as possible.",
        ],
      },
    ],
    equationReading: "Predict each row with intercept β₀ plus slope β₁ times xᵢ, then square every residual gap and add all n squares together to get RSS.",
    equation: "\\hat y_i = \\beta_0 + \\beta_1 x_i, \\qquad \\operatorname{RSS}(\\beta_0,\\beta_1)=\\sum_{i=1}^{n}(y_i-\\hat y_i)^2",
    symbols: [
      { symbol: "β₀", meaning: "The intercept: height of the line when x = 0." },
      { symbol: "β₁", meaning: "The slope: how much ŷ rises when x increases by 1." },
      { symbol: "Σᵢ₌₁ⁿ", meaning: "Summation: add the expression inside across all n rows." },
      { symbol: "RSS", meaning: "Residual sum of squares; smaller means the line sits closer to the cloud." },
    ],
    workedExample: {
      title: "Compare two candidate lines by hand on 3 points",
      steps: [
        "Points: (x=0, y=1), (x=1, y=2), (x=2, y=5).",
        "Line A (ŷ = 1 + 1·x) predicts [1, 2, 3]. Residuals: [0, 0, +2]. RSS = 0² + 0² + 2² = 4.",
        "Line B (ŷ = 2/3 + 2·x) predicts [0.67, 2.67, 4.67]. Residuals: [+0.33, −0.67, +0.33]. RSS = 0.11 + 0.44 + 0.11 = 0.67 — clearly better!",
      ],
    },
    code: "import numpy as np\n\n# Evaluate any trial pair (b0, b1) directly\nb0, b1 = 0.6, -1.2\ny_hat = b0 + b1 * x\nrss = np.sum((y - y_hat) ** 2)\nprint(f'Trial line RSS = {rss:.3f}')",
    checks: [
      {
        kind: "predict",
        question: "Line A has residuals [−3, +3, 0]. Line B has residuals [−1, −1, −1]. Which line wins on RSS?",
        options: [
          "Line B wins (RSS = 3 vs. Line A's RSS = 18)",
          "Line A wins because its raw residuals sum cleanly to zero",
          "They tie because both candidate lines leave three gaps",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: (−1)²+(−1)²+(−1)² = 3 is much smaller than (−3)²+(+3)²+0² = 18. Squaring rewards consistent small misses over wild swings.",
          "Adding signed residuals is misleading—Line A's +3 and −3 only look good because they cancel.",
          "RSS squares and sums the magnitudes; equal sample counts do not make 18 equal to 3.",
        ],
      },
      {
        kind: "misconception",
        question: "If a straight line minimizes RSS on noisy data, what must be true about its RSS?",
        options: [
          "RSS drops to zero once optimal β₀ and β₁ are chosen",
          "RSS usually stays positive due to scatter around the line",
          "The slope β₁ must stay positive to minimize residual error",
        ],
        answer: 1,
        optionFeedback: [
          "Zero RSS only happens if every dot sits on one exact straight line; real scattered data always leave positive residual noise.",
          "Right: minimizing RSS finds the lowest possible cost for that line family, not zero cost—only noise-free collinear data give RSS = 0.",
          "When data trend downward, a negative slope gives much smaller RSS than a positive one.",
        ],
      },
    ],
  },
  {
    id: "curves-and-overfitting",
    title: "Why straight lines fail, and the trap of overfitting",
    lead: "A straight line misses genuine bends (underfitting), yet a curve with unchecked freedom chases random noise (overfitting).",
    prerequisite: "You saw in Lesson 2 that the best straight line on our wave dataset still leaves huge patterned gaps.",
    visual: {
      kind: "overfitting",
      title: "Slide flexibility from rigid underfit to noise-chasing overfit",
      note: "Solid gray dots were used to fit the curve; hollow orange rings were held back as unseen new measurements.",
    },
    tryThis: [
      "Drag the slider to 'Too stiff (underfit)' and notice BOTH train RSS and unseen test RSS are large.",
      "Drag to the far right ('Chasing noise'): train RSS keeps falling, yet unseen test RSS jumps back up!",
    ],
    explanation: [
      {
        heading: "Underfitting vs. overfitting (the tailored-suit analogy)",
        body: [
          "Underfitting is like wearing a one-size-fits-all poncho: it is too stiff to follow your real shape. A straight line on a sine wave underfits because the true signal bends up and down while the model can only tilt.",
          "Overfitting is the opposite mistake: tailoring a suit so tightly around today's shirt wrinkles that it rips tomorrow. If we give a curve as many free bends as there are training dots, it can wiggle straight through every noisy measurement—driving training RSS near zero while predicting wildly wrong values in between dots.",
        ],
      },
      {
        heading: "Why training RSS alone cannot choose complexity",
        body: [
          "Every extra bend lets a curve move closer to the dots it has already seen, so training RSS almost never gets worse as flexibility grows. That is a trap: memorizing random noise hurts accuracy on fresh, unseen measurements (hollow orange rings).",
          "Good smoothing lives in the middle—curved enough to capture the signal, calm enough to ignore the day-to-day jitter.",
        ],
      },
    ],
    equationReading: "As model flexibility increases, error on the seen training dots keeps shrinking, but error on unseen test dots forms a U-shape—dropping first and rising once overfitting begins.",
    equation: "\\text{Error}_{\\text{unseen}} = \\text{Bias}^2\\;(\\text{too stiff}) + \\text{Variance}\\;(\\text{chasing noise}) + \\sigma^2",
    symbols: [
      { symbol: "Underfit", meaning: "A stiff curve that misses true bends (high training and unseen error)." },
      { symbol: "Overfit", meaning: "An overly wiggly curve that memorizes training noise and fails on unseen data." },
      { symbol: "EDF", meaning: "Effective degrees of freedom: roughly how many active bends the curve uses." },
      { symbol: "σ²", meaning: "Irreducible random noise present in every new observation." },
    ],
    workedExample: {
      title: "Why RSS = 0 on 4 training dots can be terrible at x = 2.5",
      steps: [
        "Suppose the true gentle arch at x = [1, 2, 3, 4] has heights [2, 4, 4, 2], plus today's noise [+0, +1, −1, +0], giving observed y = [2, 5, 3, 2].",
        "A rigid flat line ŷ = 3.0 misses the arch (Train RSS = 1+4+0+1 = 6): that is underfitting.",
        "A degree-3 wiggle forced through all 4 exact dots gets Train RSS = 0, yet between x=2 and x=3 it plunges steeply—scoring worse on new points than a smooth arch!",
      ],
    },
    code: "from magli.eilers import LinGAM\n\n# Too few splines or huge lambda underfits;\n# huge n_splines with tiny lambda chases every noisy bounce.\nunderfit = LinGAM(n_splines=4, lam=100.0).fit(x_train, y_train)\noverfit  = LinGAM(n_splines=18, lam=1e-8).fit(x_train, y_train)\nprint('Unseen test RSS (underfit):', np.sum((y_test - underfit.predict(x_test))**2).round(3))\nprint('Unseen test RSS (overfit) :', np.sum((y_test - overfit.predict(x_test))**2).round(3))",
    checks: [
      {
        kind: "predict",
        question: "Curve A has Train RSS = 0.05 and EDF = 16. Curve B has Train RSS = 0.90 and EDF = 5. Which is safer for predicting new dots?",
        options: [
          "Curve A is safer because smaller training RSS always predicts better",
          "Curve B may win on new dots because A spent EDF = 16 chasing noise",
          "Both curves will predict identically on unseen test observations",
        ],
        answer: 1,
        optionFeedback: [
          "Tiny training RSS on 18 dots with EDF = 16 is the classic signature of overfitting to random noise.",
          "Right: EDF = 16 on small data is nearly memorizing every point, whereas EDF = 5 retains only smooth structure.",
          "Curves with 5 vs. 16 effective bends behave very differently in the gaps between training observations.",
        ],
      },
      {
        kind: "misconception",
        question: "True or false: adding more bends to reduce training RSS always produces a better model for future measurements.",
        options: [
          "False unless the underlying signal follows a bent sine-like wave",
          "True, because smaller training RSS ensures a closer fit to truth",
          "False, because extra bends start fitting random noise past a point",
        ],
        answer: 2,
        optionFeedback: [
          "Even on genuinely curvy signals, too much flexibility starts tracing noise around the curve.",
          "Training RSS rewards memorizing random noise just as much as capturing real curves.",
          "Correct: past the sweet spot, lowering training RSS makes unseen-data predictions worse.",
        ],
      },
    ],
  },
  {
    id: "basis",
    title: "Building flexible curves from local blocks (knots & basis functions)",
    lead: "Instead of bending one high-degree formula everywhere at once, snap together smooth local hills—one weight βⱼ per hill.",
    prerequisite: "You know why we need smooth curves rather than stiff lines or wild wiggles.",
    visual: {
      kind: "basis",
      title: "Adjust one local basis hill Bⱼ(x) and watch only its neighborhood move",
      note: "The faint orange curves are fixed basis functions Bⱼ(x). Highlighted in bright orange is the one whose slider you hold; blue is their weighted sum.",
    },
    tryThis: [
      "Pick B₂(x) in the dropdown and drag its coefficient β up and down—watch the far right side of the blue curve stay completely still!",
      "Switch to B₅(x) and do the same to see its local neighborhood shift.",
    ],
    explanation: [
      {
        heading: "Why local pieces beat one giant polynomial (hose-with-stakes analogy)",
        body: [
          "A single high-degree polynomial like β₀ + β₁x + … + β₁₀x¹⁰ acts like a rigid ruler: tweaking x¹⁰ on the right whips the entire curve wildly on the left. Splines act like a garden hose pinned to stakes (called knots) placed along the x-axis. Between stakes, we lay short smooth cubic pieces that meet cleanly without sharp corners.",
          "Basis functions B₁(x), …, B_K(x) are simply the standard local hills built from those knots. Each hill rises smoothly inside one small stretch of x and drops cleanly to zero everywhere else.",
        ],
      },
      {
        heading: "Audio-equalizer intuition: f(x) = Σ βⱼ Bⱼ(x)",
        body: [
          "Think of an audio graphic equalizer: bass, low-mid, high-mid, and treble sliders each lift one frequency band without disturbing the rest. Each basis function Bⱼ(x) is one fixed band shape; its coefficient βⱼ is how high you push that slider.",
          "Once we pick the K knots, every hill Bⱼ(x) is frozen before looking at y. Fitting the curve simply solves for the K slider heights β₁, …, β_K whose weighted sum matches the data!",
        ],
      },
    ],
    equationReading: "At any input x, add up each basis hill's height Bⱼ(x) multiplied by its chosen slider weight βⱼ across all K blocks.",
    equation: "f(x)=\\sum_{j=1}^{K}\\beta_j B_j(x)",
    symbols: [
      { symbol: "Knots", meaning: "Stakes dividing the x-axis into intervals where smooth cubic pieces join." },
      { symbol: "Bⱼ(x)", meaning: "Fixed local basis curve j; zero outside its own small region of x." },
      { symbol: "βⱼ", meaning: "The slider weight chosen for hill j (positive lifts, negative dips)." },
      { symbol: "K", meaning: "Total number of basis hills available to build the curve." },
    ],
    workedExample: {
      title: "Evaluating a 3-hill sum by hand at x = 0.5",
      steps: [
        "Suppose at x = 0.5, three local hills evaluate to B₁(0.5) = 0.2, B₂(0.5) = 0.8, and B₃(0.5) = 0.0 (hill 3 does not reach x = 0.5).",
        "With weights β = [1, 4, 2], the curve height is f(0.5) = 1(0.2) + 4(0.8) + 2(0.0) = 0.2 + 3.2 + 0.0 = 3.4.",
        "If you change β₃ from 2 to 99, f(0.5) stays exactly 3.4 because B₃(0.5) = 0. That is local support.",
      ],
    },
    code: "from magli.eilers import LinGAM\n\n# n_splines chooses how many local B-spline blocks to build.\n# Notice: with tiny lam, lots of blocks still risk overfitting!\nmodel = LinGAM(n_splines=6, lam=0.01).fit(x, y)\nprint('Learned 6 basis weights:', model.coef_[:-1].round(3))",
    checks: [
      {
        kind: "predict",
        question: "At x = 0.8, hills have heights B₁=0, B₂=0.1, B₃=0.7, B₄=0.2. Which slider change alters f(0.8) the most?",
        options: [
          "Raising β₃ by +1.0, because B₃ has the biggest height there",
          "Raising β₁ by +1.0, because B₁ sits near the start of x",
          "Raising β₂ by +1.0, because B₂ overlaps adjacent splines",
        ],
        answer: 0,
        optionFeedback: [
          "Right: Δf(0.8) = 1.0 × B₃(0.8) = +0.7, seven times stronger than shifting β₂.",
          "Since B₁(0.8) = 0, changing β₁ shifts f(0.8) by 1.0 × 0 = 0 (zero impact there).",
          "Raising β₂ by +1.0 only adds 0.1 at x = 0.8 because B₂ barely reaches there.",
        ],
      },
      {
        kind: "misconception",
        question: "Why does choosing K = 25 local basis blocks NOT automatically cause worse overfitting than K = 10?",
        options: [
          "B-splines constrain every segment to stay near a linear slope",
          "Fitting optimizes the basis shapes Bⱼ(x) instead of the weights",
          "A penalty limits curvature even with many basis blocks",
        ],
        answer: 2,
        optionFeedback: [
          "25 unconstrained cubic blocks can easily wiggle sharply; only a penalty stops them.",
          "The basis shapes Bⱼ(x) are fixed beforehand from knots; fitting solves for the weights βⱼ.",
          "Exactly: K sets maximum capacity, while a smoothness penalty (next lesson!) stops extra blocks from chasing noise.",
        ],
      },
    ],
  },
  {
    id: "penalties",
    title: "Balancing fit and smoothness with a penalty (λ)",
    lead: "Keep enough basis blocks for real detail, then charge a 'wiggliness tax' λ so extra bends only stay if the data truly earn them.",
    prerequisite: "You know that basis weights β₁…β_K control local hills, and unchecked weights can overfit noise.",
    visual: {
      kind: "penalty-intro",
      title: "Slide the penalty tax λ and watch the tug-of-war between RSS and wiggliness",
      note: "The same K = 10 basis hills are active at every step—only λ changes.",
    },
    tryThis: [
      "Move λ to 1e-4: wiggliness is free, so EDF is near 9 and the curve bends tightly.",
      "Move λ to 1000: wiggliness is super expensive, so the curve collapses onto a straight line (EDF ≈ 2) even with 10 splines!",
    ],
    explanation: [
      {
        heading: "Driving through cones with a steering tax",
        body: [
          "Imagine steering through cones: you want to pass close to the cones (small RSS), but every sharp jerk of the wheel costs λ dollars (Wiggliness tax). Total Cost = Data Misfit (RSS) + λ × Wiggliness.",
          "When λ is tiny, steering jerks are cheap, so the curve weaves tightly through every noisy dot. When λ is huge, any bend is ruinously expensive, so the solver flattens the curve until steering jerks drop to zero.",
        ],
      },
      {
        heading: "Measuring wiggliness & what survives huge λ (Null space + EDF)",
        body: [
          "One concrete way to score wiggliness across neighboring heights βⱼ₋₁, βⱼ, βⱼ₊₁ is adding up (βⱼ₋₁ − 2βⱼ + βⱼ₊₁)². Notice that if three heights step steadily on a straight line (like 1, 2, 3), 1 − 2(2) + 3 = 0! (Other backends measure continuous curve bending ∫ f''(x)² dx instead, which gives the exact same zero cost to straight lines and follows the same RSS + λ × Wiggliness tradeoff.)",
          "Shapes with zero wiggliness cost—flat constants and straight tilted lines—form the penalty's null space. Because 1000 × 0 is still 0, even an enormous λ never kills a straight trend. Meanwhile, EDF (effective degrees of freedom) counts how many flexible knobs remain active: near K when λ is tiny, down to 2 (intercept + slope) when λ crushes all curvature.",
        ],
      },
    ],
    equationReading: "Choose the basis weights that minimize the sum of data misfit (RSS) plus λ times the curve's total wiggliness.",
    equation: "\\text{Total Cost} = \\operatorname{RSS} + \\lambda \\times \\text{Wiggliness}, \\qquad \\text{Wiggliness} = \\sum_{j=2}^{K-1}(\\beta_{j-1}-2\\beta_j+\\beta_{j+1})^2",
    symbols: [
      { symbol: "λ", meaning: "Smoothing parameter: price tag per unit of wiggliness (≥ 0)." },
      { symbol: "βⱼ₋₁−2βⱼ+βⱼ₊₁", meaning: "Discrete curvature check: zero when three neighboring weights lie on a line." },
      { symbol: "Null space", meaning: "Untaxed shapes (constant + straight line) that pay 0 tax even for huge λ." },
      { symbol: "EDF", meaning: "Effective degrees of freedom: ~2 for a forced line, up toward K when unpenalized." },
    ],
    workedExample: {
      title: "Scoring a straight trio vs. a spike by hand",
      steps: [
        "Straight weights β = [1, 2, 3]: curvature check is 1 − 2(2) + 3 = 0, so Wiggliness = 0² = 0. Even if λ = 1000, tax is 1000 × 0 = 0.",
        "Spiky weights β = [1, 4, 1]: curvature check is 1 − 2(4) + 1 = −6, so Wiggliness = (−6)² = 36.",
        "At λ = 0.01 the spike costs only 0.36; at λ = 10 the spike costs 360—crushing the middle bump back down!",
      ],
    },
    code: "from magli.eilers import LinGAM\n\n# Larger lam lowers effective degrees of freedom (edof)\nfor lam in [0.001, 1.0, 1000.0]:\n    m = LinGAM(n_splines=10, lam=lam).fit(x, y)\n    print(f'lam={lam:6g} -> EDF={m.statistics_[\"edof\"]:.2f}, RSS={m.statistics_[\"rss\"]:.3f}')",
    checks: [
      {
        kind: "predict",
        question: "Weights [2, 5, 8, 11] increase by +3 at every step. Under the second-difference penalty λ·Σ(βⱼ₋₁−2βⱼ+βⱼ₊₁)², what happens as λ grows from 1 to 10,000?",
        options: [
          "Penalty tax multiplies by 10,000, pushing all four weights toward zero",
          "Penalty tax stays 0 because 2−2(5)+8 = 0 and 5−2(8)+11 = 0",
          "Only the first weight gets shrunk while [8, 11] climb freely",
        ],
        answer: 1,
        optionFeedback: [
          "Multiplied by zero, even λ = 10,000 yields zero cost; linear trends survive big smoothing penalties.",
          "Correct: steady linear steps sit inside the null space, paying zero penalty regardless of how huge λ gets.",
          "Every triple in [2, 5, 8, 11] gives zero second difference, so none of the weights are charged.",
        ],
      },
      {
        kind: "misconception",
        question: "In an additive model (intercept + f₁(x₁) + f₂(x₂)), when you increase λ to infinity on f₁, what does EDF for a smooth curve settle near?",
        options: [
          "Zero, because large λ shrinks every curve parameter to zero",
          "Roughly 2 (or 1 after centering), since linear shapes cost zero",
          "K, because stronger smoothing requires extra active knobs",
        ],
        answer: 1,
        optionFeedback: [
          "Only special shrinkage penalties shrink the linear part all the way to zero; standard penalties leave lines untouched.",
          "Right: huge λ removes curvature and leaves the unpenalized null-space degrees of freedom behind.",
          "Stronger λ restricts freedom, pulling EDF down rather than up toward K.",
        ],
      },
    ],
  },
  {
    id: "vectors",
    title: "Spreadsheets as matrices: organizing the arithmetic",
    lead: "A matrix is just a neat spreadsheet table X, and Xβ multiplies every row by your knob list β at once.",
    prerequisite: "You know a model multiplies ingredients by coefficients—whether [1, x] for a line or [B₁(x), …, B_K(x)] for a spline.",
    visual: {
      kind: "matrix",
      title: "Adjust β₀ and β₁ and watch Row 1 compute its weighted receipt",
      note: "Each row of X holds one observation's ingredients; Xβ computes every row's prediction with the exact same rule.",
    },
    tryThis: [
      "Move β₀ and read the updated 'Row 1 receipt' arithmetic above the predictions.",
      "Notice the first column of X is all 1s—that is how β₀ enters every row's sum.",
    ],
    explanation: [
      {
        heading: "Order form × price list: what Xβ really is",
        body: [
          "Think of a restaurant spreadsheet X where each row is one customer's order and each column is an ingredient count. For a straight line, Customer i gets two columns: [1 flat cover-charge, xᵢ scoops].",
          "Put your price list—intercept β₀ and slope β₁—into a vertical column vector β = [β₀, β₁]. To compute Customer i's total receipt, multiply matching entries and add: (1 × β₀) + (xᵢ × β₁). That pairwise multiply-then-add operation is called a dot product.",
        ],
      },
      {
        heading: "Why the column of 1s exists, and norm shorthand ||y − Xβ||²",
        body: [
          "Without that leftmost column of 1s in X, every prediction would just be β₁xᵢ, forcing every line through (0, 0). Multiplying 1 × β₀ ensures every row adds the baseline height.",
          "For splines, X simply has K columns [B₁(xᵢ), …, B_K(xᵢ)] instead of [1, xᵢ], using the exact same row-by-row dot product. And when you see ||y − Xβ||², do not panic: those double bars mean squared Euclidean length—literally Σ(yᵢ − ŷᵢ)², our familiar RSS!",
        ],
      },
    ],
    equationReading: "Each row [1, xᵢ] of spreadsheet X dots with the knob vector [β₀, β₁] to produce prediction ŷᵢ, and ||y − Xβ||² simply abbreviates RSS.",
    equation: "X\\boldsymbol\\beta = \\begin{bmatrix}1&x_1\\\\1&x_2\\\\\\vdots&\\vdots\\\\1&x_n\\end{bmatrix}\\begin{bmatrix}\\beta_0\\\\\\beta_1\\end{bmatrix}=\\begin{bmatrix}\\hat y_1\\\\\\hat y_2\\\\\\vdots\\\\\\hat y_n\\end{bmatrix}, \\qquad \\|\\mathbf y - X\\boldsymbol\\beta\\|^2 = \\operatorname{RSS}",
    symbols: [
      { symbol: "X", meaning: "Design matrix (n rows = observations, p columns = model ingredients)." },
      { symbol: "β", meaning: "Coefficient vector (p weights we choose)." },
      { symbol: "Xβ", meaning: "Matrix-vector product: all n predictions computed row by row." },
      { symbol: "||v||²", meaning: "Squared norm: sum of squares v₁² + v₂² + … + vₙ² (so ||y−Xβ||² = RSS)." },
    ],
    workedExample: {
      title: "Full 3×2 receipt calculation by hand",
      steps: [
        "Orders table X (3×2): row 1 = [1, 0], row 2 = [1, 2], row 3 = [1, 3]. Price vector β = [10, 5] ($10 base + $5 per unit).",
        "Row 1 dot β = 1×10 + 0×5 = 10. Row 2 dot β = 1×10 + 2×5 = 20. Row 3 dot β = 1×10 + 3×5 = 25.",
        "So Xβ = [10, 20, 25]. If actual y = [12, 19, 25], residuals are r = [2, −1, 0], and ||y − Xβ||² = 2² + (−1)² + 0² = 5.",
      ],
    },
    code: "import numpy as np\n\nX = np.array([[1.0, 0.0],\n              [1.0, 2.0],\n              [1.0, 3.0]])\nbeta = np.array([10.0, 5.0])\npredictions = X @ beta  # [10., 20., 25.]\ny_obs = np.array([12.0, 19.0, 25.0])\nrss = np.sum((y_obs - predictions) ** 2)\nprint('Predictions:', predictions, 'RSS:', rss)",
    checks: [
      {
        kind: "predict",
        question: "Row 2 of a spline matrix X is [0.0, 0.5, 0.5] and β = [2, 6, 4]. What is Row 2's prediction in Xβ?",
        options: [
          "5.0, because 0.0×2 + 0.5×6 + 0.5×4 = 5.0",
          "13.0, because all weights and basis values are summed",
          "1.0, because basis heights always sum to 1",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: multiply matching entries (0 + 3 + 2) and add to get 5.0.",
          "Matrix multiplication multiplies matching positions before summing; do not add unweighted entries directly.",
          "While Bⱼ sums to 1 before multiplying β, here each entry is scaled by its corresponding weight βⱼ.",
        ],
      },
      {
        kind: "misconception",
        question: "Why can you NOT swap the order from X @ β (shape n×2 by 2×1) to β @ X?",
        options: [
          "Because shapes don't match: 2×1 cannot multiply n×2 when n ≠ 1",
          "Because β @ X implicitly divides through by the intercept column",
          "Because Python's @ operator only accepts two square matrices",
        ],
        answer: 0,
        optionFeedback: [
          "Right: inner dimensions must match (the width of the left must equal the height of the right).",
          "@ is matrix multiplication, never division.",
          "Rectangular tables multiply cleanly whenever inner counts match: (n×p) @ (p×1) = (n×1).",
        ],
      },
    ],
  },
  {
    id: "transpose-and-normal-eq",
    title: "From high-school algebra (3β = 12) to Xᵀ and XᵀX",
    lead: "In high school you 'solve for x' by dividing both sides. Here is why you cannot divide by a tall data table X—and how flipping it to Xᵀ builds a tiny square system you CAN solve.",
    prerequisite: "You know Xβ puts all n row predictions into a single expression Xβ ≈ y.",
    visual: {
      kind: "transpose-normal",
      title: "Step 1: Flip rows into columns (Xᵀ) · Step 2: Collapse tall tables into a square (XᵀX)",
      note: "Switch between the two tabs, highlight rows/columns, and click any cell in XᵀX to see its exact dot-product arithmetic.",
    },
    tryThis: [
      "On Tab 1, toggle between Column 1 and Column 2 of X and watch that exact column lie flat as a row of Xᵀ.",
      "Switch to Tab 2, check the matching '4's in (2×4) @ (4×2) = (2×2), and click cells of XᵀX to inspect how all 4 rows collapse into 2×2.",
    ],
    explanation: [
      {
        heading: "Why high-school algebra breaks on Xβ ≈ y",
        body: [
          "In school, solving 3β = 12 is easy: there is 1 equation and 1 unknown, so you divide both sides by 3 (β = 12/3 = 4). Now look at regression: Xβ ≈ y has say 36 rows (observations = 36 equations) and only 2 columns (β₀ and β₁ = 2 unknowns).",
          "Two big problems stop us from 'dividing by X': first, noisy dots never all sit on one line, so no exact β makes Xβ = y true. Second, division/inversion only exists for square tables—a tall 36×2 rectangle cannot be flipped upside down into a single '1/X' matrix.",
        ],
      },
      {
        heading: "What transposing (Xᵀ) literally does, and why XᵀX works",
        body: [
          "The transpose Xᵀ ('X transpose', written X.T in NumPy) literally tips spreadsheet X onto its side: Column 1 becomes Row 1, Column 2 becomes Row 2, so a 36×2 table becomes a 2×36 table. No numbers change—only their arrangement.",
          "Watch what happens when we multiply both sides of Xβ ≈ y on the left by Xᵀ: (2×36) @ (36×2) collapses the 36-row dimension in the middle and leaves a tiny 2×2 square matrix XᵀX, while Xᵀy collapses y into 2 summary numbers! Suddenly we have 2 equations for 2 unknowns—ordinary high-school algebra again. Even better, each row of Xᵀ dots a column of X against the residuals, so solving (XᵀX)β̂ = Xᵀy chooses the unique line that shrinks RSS to its minimum.",
        ],
      },
    ],
    equationReading: "Flip tall n×p matrix X sideways into p×n matrix Xᵀ, then multiply both sides by Xᵀ to convert Xβ ≈ y into a square p×p system (XᵀX)β̂ = Xᵀy.",
    equation: "\\underbrace{X}_{n\\times p}\\boldsymbol\\beta \\approx \\underbrace{\\mathbf y}_{n\\times 1} \\quad\\Longrightarrow\\quad \\underbrace{(X^\\top X)}_{p\\times p}\\hat{\\boldsymbol\\beta} = \\underbrace{X^\\top \\mathbf y}_{p\\times 1}",
    symbols: [
      { symbol: "Xᵀ", meaning: "Transpose (X.T in Python): rows and columns swapped, shape turns from n×p into p×n." },
      { symbol: "XᵀX", meaning: "Tiny p×p square summary matrix of all column dot products." },
      { symbol: "Xᵀy", meaning: "Length-p summary vector dotting each column of X with the response y." },
      { symbol: "(XᵀX)β̂=Xᵀy", meaning: "The normal equations: p equations in p unknowns, solvable like school algebra!" },
    ],
    workedExample: {
      title: "Solve a 3×2 dataset all the way to β₀ and β₁ by hand",
      steps: [
        "Data: (0, 1), (1, 2), (2, 5). Tall X (3×2) = [[1,0], [1,1], [1,2]], y = [1, 2, 5].",
        "Flip rows & columns to get Xᵀ (2×3) = [[1, 1, 1], [0, 1, 2]].",
        "Compute square XᵀX (2×2): top-left [1,1,1]·[1,1,1]=3, top-right/bottom-left [1,1,1]·[0,1,2]=3, bottom-right [0,1,2]·[0,1,2]=5 → [[3, 3], [3, 5]].",
        "Compute Xᵀy (2×1): row 1 [1,1,1]·[1,2,5]=8, row 2 [0,1,2]·[1,2,5]=12 → [8, 12].",
        "Now solve 2 school equations: (1) 3β₀ + 3β₁ = 8, (2) 3β₀ + 5β₁ = 12. Subtract (1) from (2): 2β₁ = 4 ⇒ β₁ = 2! Plug back into (1): 3β₀ + 6 = 8 ⇒ β₀ = 2/3.",
      ],
    },
    code: "import numpy as np\n\nX = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])\ny = np.array([1.0, 2.0, 5.0])\n\nXtX = X.T @ X  # (2, 3) @ (3, 2) -> (2, 2) square!\nXty = X.T @ y  # (2, 3) @ (3,) -> (2,)\nbeta_hat = np.linalg.solve(XtX, Xty)\nprint('Solved [beta0, beta1]:', beta_hat)  # [0.6667, 2.0]",
    checks: [
      {
        kind: "predict",
        question: "Matrix X has 50 rows (observations) and 4 columns (basis knots). What are the shapes of Xᵀ and XᵀX?",
        options: [
          "Xᵀ is 50×4 and XᵀX becomes a 50×50 covariance matrix",
          "Xᵀ is 4×50 and XᵀX is a tiny 4×4 square matrix",
          "Xᵀ is 4×4 square and XᵀX stays rectangular at 50×4",
        ],
        answer: 1,
        optionFeedback: [
          "You forgot to flip Xᵀ's dimensions: 50×4 cannot even multiply 50×4 cleanly!",
          "Right: Xᵀ swaps rows and cols to 4×50, so (4×50) @ (50×4) collapses the 50 observations into a 4×4 square.",
          "Transposing keeps all 50×4 entries—it cannot shrink X down to 4×4 before multiplying by X.",
        ],
      },
      {
        kind: "misconception",
        question: "Why doesn't multiplying both sides of Xβ ≈ y by Xᵀ throw away data when turning 50 rows into 4×4?",
        options: [
          "It drops rows 5 through 50 to match the 4 unknowns",
          "It sets every residual equal to zero by changing y",
          "Every entry of XᵀX and Xᵀy is a sum across all 50 rows",
        ],
        answer: 2,
        optionFeedback: [
          "No observation is discarded: row 50 participates in every dot product inside XᵀX and Xᵀy.",
          "Real noisy observations still leave residuals; XᵀX summarizes all 50 points into 4 balance equations.",
          "Correct: dotting 50-long columns adds contributions from every single observation.",
        ],
      },
    ],
  },
  {
    id: "least-squares",
    title: "Least squares visually: projection and orthogonality",
    lead: "Geometrically, (XᵀX)β̂ = Xᵀy drops a 90° shadow from y onto the flat plane of reachable predictions.",
    prerequisite: "You saw how multiplying by Xᵀ turns Xβ ≈ y into the square normal equations (XᵀX)β̂ = Xᵀy.",
    visual: {
      kind: "projection",
      title: "Project observations onto the column space and check Xᵀr = 0",
      note: "At the solution, residuals still exist, yet every column dotted with r vanishes.",
    },
    tryThis: [
      "Toggle 'Project onto the column space' and watch the blue line snap through the middle while max |Xᵀr| plunges to ~10⁻¹⁵.",
      "Compare the residual bars: individual residuals stay nonzero, yet their positive and negative column-weighted tilts cancel to zero!",
    ],
    explanation: [
      {
        heading: "Why Xᵀr = 0 means '90 degrees / no wiggle room left'",
        body: [
          "Imagine standing in flat sunlight with sun directly overhead: your shadow on the ground is the closest point on the floor to your head, and the invisible ray connecting your head to your shadow hits the floor at 90° (orthogonal = perpendicular = zero dot product).",
          "Every vector Xβ lives on the 'floor' of reachable predictions (the column space of X). The best fit Xβ̂ is the exact point directly beneath y: its residual vector r̂ = y − Xβ̂ stands straight up at 90° to every column of X, so Xᵀr̂ = 0. Substituting r̂ = y − Xβ̂ gives Xᵀ(y − Xβ̂) = 0, which distributes directly to (XᵀX)β̂ = Xᵀy!",
        ],
      },
      {
        heading: "Adding the smoothness penalty gives (XᵀX + P)β̂ = Xᵀy",
        body: [
          "What changes when we add our smoothness penalty βᵀPβ to RSS? Taking the same zero-slope condition simply adds Pβ̂ to the left side: (XᵀX + P)β̂ = Xᵀy.",
          "One technical detail: an unpenalized intercept plus spline hills that sum to 1 can still leave one redundant combination in XᵀX + P. The backend guides handle that cleanly—either adding a tiny numerical ridge (Eilers) or absorbing sum-to-zero constraints (Wood)—and use stable factorizations rather than explicitly inverting XᵀX.",
        ],
      },
    ],
    equationReading: "Saying residuals are perpendicular to every column (Xᵀr̂ = 0) rearranges into the normal equations (XᵀX)β̂ = Xᵀy, or (XᵀX + P)β̂ = Xᵀy when penalized.",
    equation: "X^\\top(\\mathbf y - X\\hat{\\boldsymbol\\beta}) = \\mathbf 0 \\quad\\Longleftrightarrow\\quad (X^\\top X)\\hat{\\boldsymbol\\beta}=X^\\top\\mathbf y \\qquad (\\text{penalized: } (X^\\top X + P)\\hat{\\boldsymbol\\beta}=X^\\top\\mathbf y)",
    symbols: [
      { symbol: "r̂", meaning: "Residual vector y − Xβ̂ at the optimal solution." },
      { symbol: "Orthogonal", meaning: "90° perpendicular: dot product equals zero (no directional overlap)." },
      { symbol: "Xᵀr̂ = 0", meaning: "No knob in X can nudge the prediction any closer to y." },
      { symbol: "P", meaning: "Symmetric penalty matrix charging for wiggliness." },
    ],
    workedExample: {
      title: "Checking 90° orthogonality with 2 points on a napkin",
      steps: [
        "Through the origin: x = [1, 2], y = [2, 3]. Slope β̂ = (x·y)/(x·x) = (1·2 + 2·3)/(1² + 2²) = 8 / 5 = 1.6.",
        "Predictions ŷ = [1.6, 3.2], so residuals r̂ = [2 − 1.6, 3 − 3.2] = [+0.4, −0.2].",
        "Check dot product x·r̂ = 1(+0.4) + 2(−0.2) = 0.4 − 0.4 = 0! Neither positive nor negative residuals vanish—they are orthogonal to x.",
      ],
    },
    code: "# np.linalg.lstsq finds the exact projection beta_hat\nbeta, *_ = np.linalg.lstsq(X, y, rcond=None)\nr = y - X @ beta\nprint('Column dot products with r (X.T @ r):', (X.T @ r).round(12))",
    checks: [
      {
        kind: "predict",
        question: "At a least-squares solution, Xᵀr̂ = [0, 0]. If one column of X is all 1s, what must the residual sum Σr̂ᵢ equal?",
        options: [
          "The residual sum Σr̂ᵢ must equal zero",
          "Every individual residual r̂ᵢ must be zero",
          "The sum equals the sample mean ȳ",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: dotting [1, 1, …, 1] with r̂ literally computes Σr̂ᵢ, so Xᵀr̂ = 0 guarantees residuals sum to zero.",
          "Individual residuals stay nonzero on noisy data; their positive and negative parts balance out.",
          "Setting residuals to sum to ȳ would leave constant bias that β₀ could immediately remove.",
        ],
      },
      {
        kind: "misconception",
        question: "When you add a positive wiggliness penalty (XᵀX + P)β̂ = Xᵀy, is Xᵀr̂ still guaranteed to equal 0?",
        options: [
          "Yes, least-squares residuals never shift under a penalty",
          "Yes, because larger P drives every individual residual to zero",
          "No—the penalty pulls coefficients so Xᵀr̂ equals Pβ̂",
        ],
        answer: 2,
        optionFeedback: [
          "Penalties explicitly trade slightly higher training error for smoother coefficients.",
          "Penalizing reduces curvature, never forcing a curve through every noisy observation.",
          "Right: (XᵀX + P)β̂ = Xᵀy rearranges to Xᵀ(y − Xβ̂) = Pβ̂, balancing residual tilt against smoothing pull.",
        ],
      },
    ],
  },
  {
    id: "stability",
    title: "Why computers avoid forming XᵀX numerically (QR, Cholesky, SVD)",
    lead: "Normal equations explain WHAT answer we want, yet actually multiplying XᵀX squares floating-point rounding errors. Matrix factorizations solve the same problem cleanly.",
    prerequisite: "You know (XᵀX)β̂ = Xᵀy is our exact mathematical target, and neighboring spline blocks overlap heavily.",
    visual: {
      kind: "conditioning",
      title: "Shrink δ to make two columns almost identical and compare κ(X) vs κ(XᵀX)",
      note: "Both solvers aim at the exact same β̂—the difference is how badly finite computer decimals get amplified along the way.",
    },
    tryThis: [
      "Slide log₁₀(δ) down from 0 toward −6 and watch κ(XᵀX) explode twice as fast in digits as κ(X).",
      "Check the status badge switch from 'Well-conditioned' to 'Sensitive / ill-conditioned' even though X's second column still differs from the first!",
    ],
    explanation: [
      {
        heading: "Same target equation, better numerical recipe",
        body: [
          "Never confuse the mathematical identity with the computer recipe: (XᵀX)β̂ = Xᵀy defines the right answer, yet forming XᵀX directly on a computer is dangerous whenever spline columns overlap or scale differently.",
          "A condition number κ is a wobble amplifier: if κ(X) ≈ 10⁴, tiny rounding dust in decimal digits can get amplified by 10,000× in the separate weights β₁ and β₂ (even when predictions look fine, because adding +50 to β₁ and −50 to β₂ barely moves Xβ!).",
        ],
      },
      {
        heading: "How QR, Cholesky, and SVD protect digits",
        body: [
          "Multiplying XᵀX squares the amplifier: κ(XᵀX) = κ(X)². On 16-digit double precision, κ(X) = 10⁸ leaves κ(XᵀX) = 10¹⁶, wiping out all 16 digits of accuracy! Matrix factorizations break X into clean pieces instead:",
          "QR splits X = QR where Q has perpendicular unit columns (zero distortion) and R is triangular—used in both magli backends. SVD (singular value decomposition, used by Eilers) splits an augmented table into perpendicular directions and tiny singular values σ without squaring XᵀX. Cholesky (used in Wood after QR) takes the triangular square root L of symmetric H = RᵀR + Sλ when λ > 0 stabilizes weak directions.",
        ],
      },
    ],
    equationReading: "Multiplying Xᵀ by X squares the condition number κ, throwing away twice as many decimal digits of precision when solving.",
    equation: "\\kappa(X^\\top X) = \\kappa(X)^2",
    symbols: [
      { symbol: "κ(X)", meaning: "Condition number: wobble multiplier for solving directly with X (via QR/SVD)." },
      { symbol: "δ", meaning: "Tiny gap between two almost identical columns." },
      { symbol: "QR", meaning: "Splits X into perpendicular columns Q and easy triangle R—never squares κ." },
      { symbol: "SVD", meaning: "Finds orthogonal directions and singular values σ directly on stacked [R; E]." },
    ],
    workedExample: {
      title: "Watch a 4-digit calculator erase a column by squaring",
      steps: [
        "Suppose X = [[1, 1], [0.01, 0], [0, 0.01]]. Both columns are clearly distinct on 4 digits (difference 0.01!).",
        "If we form XᵀX, the diagonal entry is 1² + 0.01² = 1 + 0.0001 = 1.0001. A 4-digit calculator rounds 1.0001 to 1.000!",
        "Every entry of XᵀX becomes [[1, 1], [1, 1]]—completely singular (det = 0), destroying the system even though X itself still had visible signal.",
      ],
    },
    code: "import numpy as np\n\n# Stable solve via QR directly on X (never forms X.T @ X)\nQ, R = np.linalg.qr(X, mode='reduced')\nbeta_qr = np.linalg.solve(R, Q.T @ y)\n\n# SVD exposes weak directions through small singular values\n_, singular_values, _ = np.linalg.svd(X, full_matrices=False)",
    checks: [
      {
        kind: "predict",
        question: "Suppose two spline columns are nearly identical (x₂ ≈ x₁). If you add +50 to β₁ and −50 to β₂, what happens to predictions Xβ?",
        options: [
          "Predictions drop to zero across every observation row",
          "Predictions jump upward by +50 across every data point",
          "Predictions barely shift, so separate weights stay unstable",
        ],
        answer: 2,
        optionFeedback: [
          "The +50 and −50 changes cancel each other out, leaving the original curve mostly intact rather than zeroing it.",
          "Only β₁ went up; β₂ dropped by the same amount on a nearly identical column.",
          "Right: many wildly different (β₁, β₂) pairs give nearly identical Xβ, making individual weights numerically touchy.",
        ],
      },
      {
        kind: "misconception",
        question: "A design matrix X has condition number κ(X) = 10⁴. Roughly what is κ(XᵀX) if you compute normal equations explicitly?",
        options: [
          "10⁸, squaring numerical sensitivity",
          "2 × 10⁴, doubling numerical sensitivity",
          "10², taking a square root of sensitivity",
        ],
        answer: 0,
        optionFeedback: [
          "Correct: κ(XᵀX) = κ(X)² = 10⁸, wasting twice as many precision digits compared to QR or SVD.",
          "Multiplying Xᵀ by X squares singular values rather than multiplying them by 2.",
          "Forming XᵀX makes conditioning quadratically worse, never better.",
        ],
      },
    ],
  },
];
