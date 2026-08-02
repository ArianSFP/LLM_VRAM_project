/*
 * Rigorous scalar and vector bounds for the token-certification experiment.
 *
 * Contract:
 * - Inputs are finite IEEE-754 binary64 values representing exact data values.
 * - Every returned interval endpoint is rounded away from the represented
 *   real result.
 * - Transcendental SiLU bounds use a range-reduced interval Taylor enclosure;
 *   they do not assume that Math.exp is correctly rounded.
 * - A floating-point basis is not silently treated as exactly orthonormal.
 *   directionalTailBound adds an explicit projector-defect term.
 *
 * This module is deliberately dependency-free and contains no model-specific
 * assumptions.
 */

const FLOAT_BUFFER = new ArrayBuffer(8);
const FLOAT_VIEW = new DataView(FLOAT_BUFFER);
const ONE_BITS = 1n;
const LN2_LOWER = 0.6931471805599452;
const LN2_UPPER = 0.6931471805599454;
const LN2_MIDPOINT = (LN2_LOWER + LN2_UPPER) / 2;
const EXP_TAYLOR_DEGREE = 28;

function assertFinite(value, name) {
  if (!Number.isFinite(value)) {
    throw new RangeError(`${name} must be finite`);
  }
}

function assertNonnegative(value, name) {
  assertFinite(value, name);
  if (value < 0) {
    throw new RangeError(`${name} must be nonnegative`);
  }
}

function assertVector(vector, name, expectedLength = undefined) {
  if (!Array.isArray(vector)) {
    throw new TypeError(`${name} must be an array`);
  }
  if (expectedLength !== undefined && vector.length !== expectedLength) {
    throw new RangeError(
      `${name} has length ${vector.length}; expected ${expectedLength}`,
    );
  }
  for (let index = 0; index < vector.length; index += 1) {
    assertFinite(vector[index], `${name}[${index}]`);
  }
}

function assertMatrix(matrix, name) {
  if (!Array.isArray(matrix) || matrix.length === 0) {
    throw new TypeError(`${name} must be a non-empty row-major matrix`);
  }
  const width = matrix[0]?.length;
  if (!Number.isInteger(width) || width < 1) {
    throw new RangeError(`${name} must have at least one column`);
  }
  for (let row = 0; row < matrix.length; row += 1) {
    assertVector(matrix[row], `${name}[${row}]`, width);
  }
  return { rows: matrix.length, columns: width };
}

export function nextUp(value) {
  if (Number.isNaN(value) || value === Number.POSITIVE_INFINITY) {
    return value;
  }
  if (value === Number.NEGATIVE_INFINITY) {
    return -Number.MAX_VALUE;
  }
  if (Object.is(value, -0) || value === 0) {
    return Number.MIN_VALUE;
  }
  FLOAT_VIEW.setFloat64(0, value, false);
  let bits = FLOAT_VIEW.getBigUint64(0, false);
  bits = value > 0 ? bits + ONE_BITS : bits - ONE_BITS;
  FLOAT_VIEW.setBigUint64(0, bits, false);
  return FLOAT_VIEW.getFloat64(0, false);
}

export function nextDown(value) {
  if (Number.isNaN(value) || value === Number.NEGATIVE_INFINITY) {
    return value;
  }
  if (value === Number.POSITIVE_INFINITY) {
    return Number.MAX_VALUE;
  }
  return -nextUp(-value);
}

function roundDown(value) {
  return Number.isFinite(value) ? nextDown(value) : value;
}

function roundUp(value) {
  return Number.isFinite(value) ? nextUp(value) : value;
}

export function addDown(left, right) {
  return roundDown(left + right);
}

export function addUp(left, right) {
  return roundUp(left + right);
}

export function subtractDown(left, right) {
  return roundDown(left - right);
}

export function subtractUp(left, right) {
  return roundUp(left - right);
}

export function multiplyDown(left, right) {
  return roundDown(left * right);
}

export function multiplyUp(left, right) {
  return roundUp(left * right);
}

export function divideDown(left, right) {
  if (right === 0) {
    throw new RangeError("division by zero");
  }
  return roundDown(left / right);
}

export function divideUp(left, right) {
  if (right === 0) {
    throw new RangeError("division by zero");
  }
  return roundUp(left / right);
}

export function sqrtDown(value) {
  if (value < 0 || Number.isNaN(value)) {
    throw new RangeError("sqrt input must be nonnegative");
  }
  if (value === 0 || value === Number.POSITIVE_INFINITY) {
    return value;
  }
  let candidate = Math.sqrt(value);
  /*
   * Do not rely on a transcendental-library accuracy promise. The directed
   * product check proves that candidate^2 <= value before it is returned.
   * Math.sqrt supplies only the nearby starting point.
   */
  while (multiplyUp(candidate, candidate) > value) {
    candidate = nextDown(candidate);
  }
  return candidate;
}

export function sqrtUp(value) {
  if (value < 0 || Number.isNaN(value)) {
    throw new RangeError("sqrt input must be nonnegative");
  }
  if (value === 0 || value === Number.POSITIVE_INFINITY) {
    return value;
  }
  let candidate = Math.sqrt(value);
  while (multiplyDown(candidate, candidate) < value) {
    candidate = nextUp(candidate);
  }
  return candidate;
}

export function makeInterval(lower, upper) {
  if (Number.isNaN(lower) || Number.isNaN(upper) || lower > upper) {
    throw new RangeError(`invalid interval [${lower}, ${upper}]`);
  }
  return Object.freeze([lower, upper]);
}

export function pointInterval(value) {
  assertFinite(value, "point");
  return makeInterval(value, value);
}

export function intervalAdd(left, right) {
  return makeInterval(
    addDown(left[0], right[0]),
    addUp(left[1], right[1]),
  );
}

export function intervalSubtract(left, right) {
  return makeInterval(
    subtractDown(left[0], right[1]),
    subtractUp(left[1], right[0]),
  );
}

export function intervalMultiply(left, right) {
  const lowerProducts = [
    multiplyDown(left[0], right[0]),
    multiplyDown(left[0], right[1]),
    multiplyDown(left[1], right[0]),
    multiplyDown(left[1], right[1]),
  ];
  const upperProducts = [
    multiplyUp(left[0], right[0]),
    multiplyUp(left[0], right[1]),
    multiplyUp(left[1], right[0]),
    multiplyUp(left[1], right[1]),
  ];
  if (
    lowerProducts.some(Number.isNaN) ||
    upperProducts.some(Number.isNaN)
  ) {
    return makeInterval(
      Number.NEGATIVE_INFINITY,
      Number.POSITIVE_INFINITY,
    );
  }
  return makeInterval(
    Math.min(...lowerProducts),
    Math.max(...upperProducts),
  );
}

export function intervalDivide(numerator, denominator) {
  if (denominator[0] <= 0 && denominator[1] >= 0) {
    throw new RangeError("denominator interval contains zero");
  }
  const reciprocal = makeInterval(
    divideDown(1, denominator[1]),
    divideUp(1, denominator[0]),
  );
  return intervalMultiply(numerator, reciprocal);
}

export function intervalSquare(valueInterval) {
  const [lower, upper] = valueInterval;
  if (lower <= 0 && upper >= 0) {
    return makeInterval(
      0,
      Math.max(multiplyUp(lower, lower), multiplyUp(upper, upper)),
    );
  }
  const lowerSquare = multiplyDown(lower, lower);
  const upperSquare = multiplyDown(upper, upper);
  return makeInterval(
    Math.max(0, Math.min(lowerSquare, upperSquare)),
    Math.max(multiplyUp(lower, lower), multiplyUp(upper, upper)),
  );
}

export function intervalContains(valueInterval, value) {
  return value >= valueInterval[0] && value <= valueInterval[1];
}

function intervalAbsoluteUpper(valueInterval) {
  return Math.max(Math.abs(valueInterval[0]), Math.abs(valueInterval[1]));
}

function dotInterval(left, rightIntervals) {
  let total = pointInterval(0);
  for (let index = 0; index < left.length; index += 1) {
    total = intervalAdd(
      total,
      intervalMultiply(pointInterval(left[index]), rightIntervals[index]),
    );
  }
  return total;
}

function pointDotInterval(left, right) {
  return dotInterval(left, right.map(pointInterval));
}

function normUpperOfIntervals(vectorIntervals) {
  let squaredNormUpper = 0;
  for (const valueInterval of vectorIntervals) {
    const maximumMagnitude = intervalAbsoluteUpper(valueInterval);
    squaredNormUpper = addUp(
      squaredNormUpper,
      multiplyUp(maximumMagnitude, maximumMagnitude),
    );
  }
  return sqrtUp(Math.max(0, squaredNormUpper));
}

export function l2NormInterval(vector) {
  assertVector(vector, "vector");
  let squaredLower = 0;
  let squaredUpper = 0;
  for (const value of vector) {
    squaredLower = addDown(
      squaredLower,
      Math.max(0, multiplyDown(value, value)),
    );
    squaredUpper = addUp(squaredUpper, multiplyUp(value, value));
  }
  return makeInterval(
    sqrtDown(Math.max(0, squaredLower)),
    sqrtUp(Math.max(0, squaredUpper)),
  );
}

function vectorSubtractPoint(left, right) {
  return left.map((value, index) => value - right[index]);
}

function scalePointVector(vector, scalar) {
  return vector.map((value) => value * scalar);
}

function pointNorm(vector) {
  return Math.hypot(...vector);
}

/**
 * Deterministic two-pass modified Gram-Schmidt.
 *
 * The returned basis is an array of column vectors. A canonical sign is
 * chosen so that the largest-magnitude coordinate is nonnegative.
 */
export function buildOrthonormalBasis(
  directions,
  { dependencyTolerance = 1e-12 } = {},
) {
  if (!Array.isArray(directions) || directions.length === 0) {
    throw new TypeError("directions must be a non-empty array");
  }
  const dimension = directions[0]?.length;
  if (!Number.isInteger(dimension) || dimension < 1) {
    throw new RangeError("directions must have positive dimension");
  }
  const basis = [];
  for (let directionIndex = 0; directionIndex < directions.length; directionIndex += 1) {
    assertVector(
      directions[directionIndex],
      `directions[${directionIndex}]`,
      dimension,
    );
    let candidate = [...directions[directionIndex]];
    const originalNorm = pointNorm(candidate);
    if (!(originalNorm > 0)) {
      throw new RangeError(`direction ${directionIndex} is zero`);
    }
    for (let pass = 0; pass < 2; pass += 1) {
      for (const column of basis) {
        const coefficient = candidate.reduce(
          (sum, value, index) => sum + value * column[index],
          0,
        );
        candidate = candidate.map(
          (value, index) => value - coefficient * column[index],
        );
      }
    }
    const norm = pointNorm(candidate);
    if (!(norm > dependencyTolerance * originalNorm)) {
      throw new RangeError(
        `direction ${directionIndex} is linearly dependent at tolerance ${dependencyTolerance}`,
      );
    }
    candidate = scalePointVector(candidate, 1 / norm);
    let pivot = 0;
    for (let index = 1; index < dimension; index += 1) {
      if (Math.abs(candidate[index]) > Math.abs(candidate[pivot])) {
        pivot = index;
      }
    }
    if (candidate[pivot] < 0) {
      candidate = scalePointVector(candidate, -1);
    }
    basis.push(candidate);
  }
  return basis;
}

export function checkOrthonormalBasis(basis) {
  if (!Array.isArray(basis)) {
    throw new TypeError("basis must be an array of column vectors");
  }
  if (basis.length === 0) {
    return {
      dimension: 0,
      rank: 0,
      maximumAbsoluteGramError: 0,
      gramDefectFrobeniusUpper: 0,
      rigorousOrthonormal: true,
    };
  }
  const dimension = basis[0]?.length;
  for (let column = 0; column < basis.length; column += 1) {
    assertVector(basis[column], `basis[${column}]`, dimension);
  }
  let maximumAbsoluteGramError = 0;
  let defectSquaredUpper = 0;
  let everyGramIntervalContainsTarget = true;
  for (let left = 0; left < basis.length; left += 1) {
    for (let right = 0; right < basis.length; right += 1) {
      const gram = pointDotInterval(basis[left], basis[right]);
      const target = left === right ? 1 : 0;
      const defect = intervalSubtract(pointInterval(target), gram);
      maximumAbsoluteGramError = Math.max(
        maximumAbsoluteGramError,
        Math.abs(
          basis[left].reduce(
            (sum, value, index) => sum + value * basis[right][index],
            0,
          ) - target,
        ),
      );
      const defectMagnitude = intervalAbsoluteUpper(defect);
      defectSquaredUpper = addUp(
        defectSquaredUpper,
        multiplyUp(defectMagnitude, defectMagnitude),
      );
      everyGramIntervalContainsTarget &&=
        gram[0] <= target && gram[1] >= target;
    }
  }
  const gramDefectFrobeniusUpper = sqrtUp(defectSquaredUpper);
  return {
    dimension,
    rank: basis.length,
    maximumAbsoluteGramError,
    gramDefectFrobeniusUpper,
    rigorousOrthonormal:
      everyGramIntervalContainsTarget &&
      gramDefectFrobeniusUpper === 0,
  };
}

function matrixTransposeVectorIntervals(matrix, vector) {
  const { rows, columns } = assertMatrix(matrix, "matrix");
  assertVector(vector, "vector", rows);
  const result = [];
  for (let column = 0; column < columns; column += 1) {
    let total = pointInterval(0);
    for (let row = 0; row < rows; row += 1) {
      total = intervalAdd(
        total,
        intervalMultiply(
          pointInterval(matrix[row][column]),
          pointInterval(vector[row]),
        ),
      );
    }
    result.push(total);
  }
  return result;
}

function complementProjectionIntervals(vectorIntervals, basis) {
  if (basis.length === 0) {
    return vectorIntervals.map(([lower, upper]) => makeInterval(lower, upper));
  }
  const dimension = vectorIntervals.length;
  for (let column = 0; column < basis.length; column += 1) {
    assertVector(basis[column], `basis[${column}]`, dimension);
  }
  const coefficients = basis.map((column) =>
    dotInterval(column, vectorIntervals),
  );
  const result = [];
  for (let coordinate = 0; coordinate < dimension; coordinate += 1) {
    let projected = pointInterval(0);
    for (let column = 0; column < basis.length; column += 1) {
      projected = intervalAdd(
        projected,
        intervalMultiply(
          pointInterval(basis[column][coordinate]),
          coefficients[column],
        ),
      );
    }
    result.push(intervalSubtract(vectorIntervals[coordinate], projected));
  }
  return result;
}

function projectionDefectOperatorUpper(basis, dimension) {
  if (basis.length === 0) {
    return 0;
  }
  let basisFrobeniusSquaredUpper = 0;
  for (let column = 0; column < basis.length; column += 1) {
    assertVector(basis[column], `basis[${column}]`, dimension);
    for (const value of basis[column]) {
      basisFrobeniusSquaredUpper = addUp(
        basisFrobeniusSquaredUpper,
        multiplyUp(value, value),
      );
    }
  }
  let gramDefectSquaredUpper = 0;
  for (let left = 0; left < basis.length; left += 1) {
    for (let right = 0; right < basis.length; right += 1) {
      const target = left === right ? 1 : 0;
      const gram = pointDotInterval(basis[left], basis[right]);
      const defect = intervalSubtract(pointInterval(target), gram);
      const magnitude = intervalAbsoluteUpper(defect);
      gramDefectSquaredUpper = addUp(
        gramDefectSquaredUpper,
        multiplyUp(magnitude, magnitude),
      );
    }
  }
  return multiplyUp(
    basisFrobeniusSquaredUpper,
    sqrtUp(gramDefectSquaredUpper),
  );
}

/**
 * Soundly bounds |a^T R Q x| for Q = I - P P^T.
 *
 * For an exactly orthonormal P:
 *   |a^T R Q x| <= ||Q R^T a||_2 ||Q x||_2.
 *
 * Binary64 columns are generally only approximately orthonormal. For them:
 *   v^T Q x = (Qv)^T(Qx) + v^T(Q-Q^2)x
 * and
 *   ||Q-Q^2||_2 <= ||P||_F^2 ||I-P^T P||_F.
 *
 * The second term is always retained, so a tolerance check can never
 * authorize an unsound omission.
 */
export function directionalTailBound({ residual, a, x, basis = [] }) {
  const { rows, columns } = assertMatrix(residual, "residual");
  assertVector(a, "a", rows);
  assertVector(x, "x", columns);
  if (!Array.isArray(basis)) {
    throw new TypeError("basis must be an array");
  }
  const vIntervals = matrixTransposeVectorIntervals(residual, a);
  const xIntervals = x.map(pointInterval);
  const qVIntervals = complementProjectionIntervals(vIntervals, basis);
  const qXIntervals = complementProjectionIntervals(xIntervals, basis);
  const qVNormUpper = normUpperOfIntervals(qVIntervals);
  const qXNormUpper = normUpperOfIntervals(qXIntervals);
  const tailProduct = multiplyUp(qVNormUpper, qXNormUpper);
  const defectOperatorUpper = projectionDefectOperatorUpper(basis, columns);
  const vNormUpper = normUpperOfIntervals(vIntervals);
  const xNormUpper = l2NormInterval(x)[1];
  const defectContribution = multiplyUp(
    multiplyUp(defectOperatorUpper, vNormUpper),
    xNormUpper,
  );
  return {
    bound: addUp(tailProduct, defectContribution),
    tailProduct,
    defectContribution,
    defectOperatorUpper,
    qVNormUpper,
    qXNormUpper,
    vNormUpper,
    xNormUpper,
  };
}

export function coefficientErrorBound({ sensitivity, errorRadii }) {
  assertVector(sensitivity, "sensitivity");
  const radii = typeof errorRadii === "number"
    ? sensitivity.map(() => errorRadii)
    : errorRadii;
  assertVector(radii, "errorRadii", sensitivity.length);
  let bound = 0;
  const contributions = [];
  for (let index = 0; index < sensitivity.length; index += 1) {
    assertNonnegative(radii[index], `errorRadii[${index}]`);
    const contribution = multiplyUp(
      Math.abs(sensitivity[index]),
      radii[index],
    );
    contributions.push(contribution);
    bound = addUp(bound, contribution);
  }
  return { bound, contributions };
}

export function projectionCoefficientErrorBound({
  residual,
  a,
  basis,
  errorRadii,
}) {
  const { rows, columns } = assertMatrix(residual, "residual");
  assertVector(a, "a", rows);
  if (!Array.isArray(basis)) {
    throw new TypeError("basis must be an array");
  }
  const vIntervals = matrixTransposeVectorIntervals(residual, a);
  const sensitivityIntervals = basis.map((column, index) => {
    assertVector(column, `basis[${index}]`, columns);
    return dotInterval(column, vIntervals);
  });
  const radii = typeof errorRadii === "number"
    ? basis.map(() => errorRadii)
    : errorRadii;
  assertVector(radii, "errorRadii", basis.length);
  let bound = 0;
  const contributions = [];
  for (let index = 0; index < basis.length; index += 1) {
    assertNonnegative(radii[index], `errorRadii[${index}]`);
    const contribution = multiplyUp(
      intervalAbsoluteUpper(sensitivityIntervals[index]),
      radii[index],
    );
    contributions.push(contribution);
    bound = addUp(bound, contribution);
  }
  return { bound, contributions, sensitivityIntervals };
}

export function rmsNormPoint(input, gamma, epsilon) {
  assertVector(input, "input");
  assertVector(gamma, "gamma", input.length);
  assertNonnegative(epsilon, "epsilon");
  if (epsilon === 0 && input.every((value) => value === 0)) {
    throw new RangeError("RMSNorm is undefined at zero when epsilon is zero");
  }
  const meanSquare =
    input.reduce((sum, value) => sum + value * value, 0) / input.length;
  const denominator = Math.sqrt(meanSquare + epsilon);
  return input.map((value, index) => gamma[index] * value / denominator);
}

/**
 * L2-ball RMSNorm certificate.
 *
 * Let g(h)=h/sqrt(||h||^2/d+epsilon). Its Jacobian has tangential
 * eigenvalue 1/s and radial eigenvalue epsilon/s^3, where
 * s=sqrt(||h||^2/d+epsilon). The operator norm is therefore <=1/s.
 * On B(center,E), ||h|| >= max(||center||-E,0), yielding the returned
 * denominator lower bound. diag(gamma) contributes ||gamma||_infinity.
 */
export function rmsNormL2Bound({ center, radius, gamma, epsilon }) {
  assertVector(center, "center");
  assertVector(gamma, "gamma", center.length);
  assertNonnegative(radius, "radius");
  assertNonnegative(epsilon, "epsilon");
  if (epsilon === 0) {
    throw new RangeError(
      "a finite global RMSNorm Lipschitz bound requires epsilon > 0",
    );
  }
  const centerNormInterval = l2NormInterval(center);
  const normLowerOnBall = Math.max(
    0,
    subtractDown(centerNormInterval[0], radius),
  );
  const normLowerSquared = Math.max(
    0,
    multiplyDown(normLowerOnBall, normLowerOnBall),
  );
  const meanSquareLower = Math.max(
    0,
    divideDown(normLowerSquared, center.length),
  );
  const denominatorSquareLower = Math.max(
    0,
    addDown(meanSquareLower, epsilon),
  );
  const denominatorLower = sqrtDown(denominatorSquareLower);
  if (!(denominatorLower > 0)) {
    throw new RangeError("failed to derive a positive denominator lower bound");
  }
  const gammaInfinityNorm = Math.max(...gamma.map(Math.abs));
  const lipschitzUpper = divideUp(
    gammaInfinityNorm,
    denominatorLower,
  );
  const outputRadius = multiplyUp(lipschitzUpper, radius);
  return {
    outputRadius,
    lipschitzUpper,
    denominatorLower,
    normLowerOnBall,
    centerNormInterval,
    gammaInfinityNorm,
  };
}

function validateIntervals(intervals, name) {
  if (!Array.isArray(intervals)) {
    throw new TypeError(`${name} must be an array`);
  }
  return intervals.map((entry, index) => {
    if (!Array.isArray(entry) || entry.length !== 2) {
      throw new TypeError(`${name}[${index}] must be [lower, upper]`);
    }
    return makeInterval(entry[0], entry[1]);
  });
}

export function rmsNormCoordinateIntervals({
  inputIntervals,
  gamma,
  epsilon,
}) {
  const inputs = validateIntervals(inputIntervals, "inputIntervals");
  assertVector(gamma, "gamma", inputs.length);
  assertNonnegative(epsilon, "epsilon");
  if (epsilon === 0) {
    throw new RangeError("coordinate RMSNorm bounds require epsilon > 0");
  }
  let squareSumLower = 0;
  let squareSumUpper = 0;
  for (const inputInterval of inputs) {
    const squared = intervalSquare(inputInterval);
    squareSumLower = addDown(squareSumLower, squared[0]);
    squareSumUpper = addUp(squareSumUpper, squared[1]);
  }
  const denominatorLower = sqrtDown(
    Math.max(
      0,
      addDown(
        divideDown(Math.max(0, squareSumLower), inputs.length),
        epsilon,
      ),
    ),
  );
  const denominatorUpper = sqrtUp(
    addUp(divideUp(squareSumUpper, inputs.length), epsilon),
  );
  const denominatorInterval = makeInterval(
    denominatorLower,
    denominatorUpper,
  );
  const outputIntervals = inputs.map((inputInterval, index) =>
    intervalMultiply(
      pointInterval(gamma[index]),
      intervalDivide(inputInterval, denominatorInterval),
    ),
  );
  return { outputIntervals, denominatorInterval };
}

export function rmsNormL2CoordinateIntervals({
  center,
  radius,
  gamma,
  epsilon,
}) {
  assertVector(center, "center");
  assertVector(gamma, "gamma", center.length);
  assertNonnegative(radius, "radius");
  assertNonnegative(epsilon, "epsilon");
  if (epsilon === 0) {
    throw new RangeError("coordinate RMSNorm bounds require epsilon > 0");
  }
  const centerNorm = l2NormInterval(center);
  const minimumNorm = Math.max(0, subtractDown(centerNorm[0], radius));
  const maximumNorm = addUp(centerNorm[1], radius);
  const denominatorLower = sqrtDown(
    Math.max(
      0,
      addDown(
        divideDown(
          Math.max(0, multiplyDown(minimumNorm, minimumNorm)),
          center.length,
        ),
        epsilon,
      ),
    ),
  );
  const denominatorUpper = sqrtUp(
    addUp(
      divideUp(multiplyUp(maximumNorm, maximumNorm), center.length),
      epsilon,
    ),
  );
  const denominatorInterval = makeInterval(
    denominatorLower,
    denominatorUpper,
  );
  const inputIntervals = center.map((value) =>
    makeInterval(subtractDown(value, radius), addUp(value, radius)),
  );
  const outputIntervals = inputIntervals.map((inputInterval, index) =>
    intervalMultiply(
      pointInterval(gamma[index]),
      intervalDivide(inputInterval, denominatorInterval),
    ),
  );
  return { outputIntervals, denominatorInterval, inputIntervals };
}

/*
 * Certified exp enclosure for x<=0. Range reduction uses a decimal interval
 * known to contain ln(2), followed by interval Taylor arithmetic. With
 * nearest-integer reduction, |r|<0.36 and exp(|r|)<2, so the Lagrange
 * remainder is bounded by 2|r|^(N+1)/(N+1)!.
 */
export function expIntervalNonpositive(value) {
  if (value === Number.NEGATIVE_INFINITY) {
    return makeInterval(0, 0);
  }
  assertFinite(value, "exp input");
  if (value > 0) {
    throw new RangeError("expIntervalNonpositive requires x <= 0");
  }
  if (value < -745.2) {
    return makeInterval(0, Number.MIN_VALUE);
  }
  const power = Math.round(value / LN2_MIDPOINT);
  if (power < -1074) {
    return makeInterval(0, Number.MIN_VALUE);
  }
  const scaledLn2 = power >= 0
    ? makeInterval(
      multiplyDown(power, LN2_LOWER),
      multiplyUp(power, LN2_UPPER),
    )
    : makeInterval(
      multiplyDown(power, LN2_UPPER),
      multiplyUp(power, LN2_LOWER),
    );
  const remainder = intervalSubtract(pointInterval(value), scaledLn2);
  const remainderMagnitude = intervalAbsoluteUpper(remainder);
  if (!(remainderMagnitude < 0.36)) {
    throw new Error("internal exp range reduction invariant failed");
  }
  let term = pointInterval(1);
  let sum = pointInterval(1);
  for (let degree = 1; degree <= EXP_TAYLOR_DEGREE; degree += 1) {
    term = intervalDivide(
      intervalMultiply(term, remainder),
      pointInterval(degree),
    );
    sum = intervalAdd(sum, term);
  }
  let remainderUpper = 1;
  for (let degree = 1; degree <= EXP_TAYLOR_DEGREE + 1; degree += 1) {
    remainderUpper = divideUp(
      multiplyUp(remainderUpper, remainderMagnitude),
      degree,
    );
  }
  remainderUpper = multiplyUp(2, remainderUpper);
  const enclosedTaylor = makeInterval(
    Math.max(0, subtractDown(sum[0], remainderUpper)),
    addUp(sum[1], remainderUpper),
  );
  const scale = 2 ** power;
  const result = intervalMultiply(pointInterval(scale), enclosedTaylor);
  return makeInterval(Math.max(0, result[0]), result[1]);
}

function sigmoidPointInterval(value) {
  assertFinite(value, "sigmoid input");
  if (value >= 0) {
    const exponential = expIntervalNonpositive(-value);
    const denominator = intervalAdd(pointInterval(1), exponential);
    return intervalDivide(pointInterval(1), denominator);
  }
  const exponential = expIntervalNonpositive(value);
  return intervalDivide(
    exponential,
    intervalAdd(pointInterval(1), exponential),
  );
}

function sigmoidRangeInterval(lower, upper) {
  return makeInterval(
    sigmoidPointInterval(lower)[0],
    sigmoidPointInterval(upper)[1],
  );
}

function siluPointInterval(value) {
  return intervalMultiply(pointInterval(value), sigmoidPointInterval(value));
}

function stationaryEquationInterval(value) {
  const exponential = expIntervalNonpositive(value);
  const denominator = intervalAdd(pointInterval(1), exponential);
  return intervalAdd(
    pointInterval(1),
    intervalDivide(pointInterval(value), denominator),
  );
}

let cachedSiluStationaryPoint;

export function siluStationaryPointInterval() {
  if (cachedSiluStationaryPoint) {
    return cachedSiluStationaryPoint;
  }
  let lower = -2;
  let upper = -0.5;
  const lowerSign = stationaryEquationInterval(lower);
  const upperSign = stationaryEquationInterval(upper);
  if (!(lowerSign[1] < 0 && upperSign[0] > 0)) {
    throw new Error("failed to bracket the SiLU stationary point");
  }
  for (let iteration = 0; iteration < 80; iteration += 1) {
    const midpoint = (lower + upper) / 2;
    if (midpoint === lower || midpoint === upper) {
      break;
    }
    const equation = stationaryEquationInterval(midpoint);
    if (equation[1] < 0) {
      lower = midpoint;
    } else if (equation[0] > 0) {
      upper = midpoint;
    } else {
      break;
    }
  }
  cachedSiluStationaryPoint = makeInterval(lower, upper);
  return cachedSiluStationaryPoint;
}

/**
 * Sound SiLU interval. SiLU has exactly one stationary point on the negative
 * axis because 1+x/(1+exp(x)) is strictly increasing for x<0. Endpoints and
 * the stationary-point enclosure are all included.
 */
export function siluInterval(inputInterval) {
  const [lower, upper] = makeInterval(inputInterval[0], inputInterval[1]);
  const lowerValue = siluPointInterval(lower);
  const upperValue = siluPointInterval(upper);
  let outputLower = Math.min(lowerValue[0], upperValue[0]);
  let outputUpper = Math.max(lowerValue[1], upperValue[1]);
  const stationaryPoint = siluStationaryPointInterval();
  if (
    lower <= stationaryPoint[1] &&
    upper >= stationaryPoint[0]
  ) {
    const intersection = makeInterval(
      Math.max(lower, stationaryPoint[0]),
      Math.min(upper, stationaryPoint[1]),
    );
    const stationaryValue = intervalMultiply(
      intersection,
      sigmoidRangeInterval(intersection[0], intersection[1]),
    );
    outputLower = Math.min(outputLower, stationaryValue[0]);
    outputUpper = Math.max(outputUpper, stationaryValue[1]);
  }
  return makeInterval(outputLower, outputUpper);
}

export function productInterval(left, right) {
  return intervalMultiply(
    makeInterval(left[0], left[1]),
    makeInterval(right[0], right[1]),
  );
}

export function routedAggregateL2Bound({
  weights,
  expertErrorRadii,
  weightErrorRadii = undefined,
  expertCenterNorms = undefined,
}) {
  assertVector(weights, "weights");
  assertVector(
    expertErrorRadii,
    "expertErrorRadii",
    weights.length,
  );
  const weightErrors = weightErrorRadii === undefined
    ? weights.map(() => 0)
    : weightErrorRadii;
  const centerNorms = expertCenterNorms === undefined
    ? weights.map(() => 0)
    : expertCenterNorms;
  assertVector(weightErrors, "weightErrorRadii", weights.length);
  assertVector(centerNorms, "expertCenterNorms", weights.length);
  let projectionContribution = 0;
  let routingWeightContribution = 0;
  const perExpert = [];
  for (let expert = 0; expert < weights.length; expert += 1) {
    assertNonnegative(
      expertErrorRadii[expert],
      `expertErrorRadii[${expert}]`,
    );
    assertNonnegative(weightErrors[expert], `weightErrorRadii[${expert}]`);
    assertNonnegative(centerNorms[expert], `expertCenterNorms[${expert}]`);
    const projection = multiplyUp(
      Math.abs(weights[expert]),
      expertErrorRadii[expert],
    );
    const routing = multiplyUp(
      weightErrors[expert],
      addUp(centerNorms[expert], expertErrorRadii[expert]),
    );
    projectionContribution = addUp(projectionContribution, projection);
    routingWeightContribution = addUp(routingWeightContribution, routing);
    perExpert.push({
      projectionContribution: projection,
      routingWeightContribution: routing,
      total: addUp(projection, routing),
    });
  }
  return {
    bound: addUp(projectionContribution, routingWeightContribution),
    projectionContribution,
    routingWeightContribution,
    perExpert,
  };
}

export function routedAggregateCoordinateIntervals({
  weightIntervals,
  expertOutputIntervals,
}) {
  const weights = validateIntervals(weightIntervals, "weightIntervals");
  if (
    !Array.isArray(expertOutputIntervals) ||
    expertOutputIntervals.length !== weights.length ||
    weights.length === 0
  ) {
    throw new RangeError(
      "expertOutputIntervals must have one entry per weight",
    );
  }
  const outputs = expertOutputIntervals.map((entry, expert) =>
    validateIntervals(entry, `expertOutputIntervals[${expert}]`),
  );
  const width = outputs[0].length;
  if (outputs.some((entry) => entry.length !== width)) {
    throw new RangeError("all expert outputs must have the same width");
  }
  const aggregate = [];
  for (let coordinate = 0; coordinate < width; coordinate += 1) {
    let total = pointInterval(0);
    for (let expert = 0; expert < weights.length; expert += 1) {
      total = intervalAdd(
        total,
        intervalMultiply(weights[expert], outputs[expert][coordinate]),
      );
    }
    aggregate.push(total);
  }
  return aggregate;
}

export function pairwiseUnembeddingBound({
  candidateRow,
  competitorRow,
  hiddenRadius,
}) {
  assertVector(candidateRow, "candidateRow");
  assertVector(competitorRow, "competitorRow", candidateRow.length);
  assertNonnegative(hiddenRadius, "hiddenRadius");
  const differenceIntervals = candidateRow.map((value, index) =>
    intervalSubtract(
      pointInterval(value),
      pointInterval(competitorRow[index]),
    ),
  );
  const rowDifferenceNormUpper = normUpperOfIntervals(differenceIntervals);
  return {
    bound: multiplyUp(rowDifferenceNormUpper, hiddenRadius),
    rowDifferenceNormUpper,
  };
}

function rowNormUpper(row) {
  return l2NormInterval(row)[1];
}

export function greedyArgmax(logits) {
  assertVector(logits, "logits");
  if (logits.length === 0) {
    throw new RangeError("logits must be non-empty");
  }
  let best = 0;
  for (let token = 1; token < logits.length; token += 1) {
    if (logits[token] > logits[best]) {
      best = token;
    }
  }
  return best;
}

export function exactTopK(logits, k) {
  assertVector(logits, "logits");
  if (!Number.isInteger(k) || k < 0 || k > logits.length) {
    throw new RangeError("k is outside the vocabulary");
  }
  return logits
    .map((value, token) => ({ value, token }))
    .sort((left, right) => right.value - left.value || left.token - right.token)
    .slice(0, k)
    .map(({ token }) => token);
}

export function certifyPairwiseMargins({
  shadowLogits,
  candidate,
  marginBounds,
}) {
  assertVector(shadowLogits, "shadowLogits");
  assertVector(marginBounds, "marginBounds", shadowLogits.length);
  if (
    !Number.isInteger(candidate) ||
    candidate < 0 ||
    candidate >= shadowLogits.length
  ) {
    throw new RangeError("candidate is outside the vocabulary");
  }
  let certificateSlack = Number.POSITIVE_INFINITY;
  let worstCompetitor = null;
  const competitors = [];
  for (let token = 0; token < shadowLogits.length; token += 1) {
    if (token === candidate) {
      continue;
    }
    assertNonnegative(marginBounds[token], `marginBounds[${token}]`);
    const shadowMarginLower = subtractDown(
      shadowLogits[candidate],
      shadowLogits[token],
    );
    const slackLower = subtractDown(
      shadowMarginLower,
      marginBounds[token],
    );
    competitors.push({
      token,
      shadowMarginLower,
      bound: marginBounds[token],
      slackLower,
    });
    if (slackLower < certificateSlack) {
      certificateSlack = slackLower;
      worstCompetitor = token;
    }
  }
  return {
    certified: certificateSlack > 0,
    certificateSlack,
    worstCompetitor,
    competitors,
    strictInequality: true,
  };
}

/**
 * Full-vocabulary L2 certificate.
 *
 * Tight competitors use ||u_d-u_j|| E. Every token outside the tight set is
 * still covered by:
 *   lower(z_d) = zhat_d - ||u_d||E
 *   upper(z_j) = zhat_j + ||u_j||E.
 */
export function certifyVocabularyL2({
  shadowLogits,
  unembeddingRows,
  candidate,
  hiddenRadius,
  tightCompetitors = [],
}) {
  assertVector(shadowLogits, "shadowLogits");
  assertNonnegative(hiddenRadius, "hiddenRadius");
  if (
    !Array.isArray(unembeddingRows) ||
    unembeddingRows.length !== shadowLogits.length
  ) {
    throw new RangeError("one unembedding row is required per token");
  }
  const width = unembeddingRows[0]?.length;
  for (let token = 0; token < unembeddingRows.length; token += 1) {
    assertVector(
      unembeddingRows[token],
      `unembeddingRows[${token}]`,
      width,
    );
  }
  if (
    !Number.isInteger(candidate) ||
    candidate < 0 ||
    candidate >= shadowLogits.length
  ) {
    throw new RangeError("candidate is outside the vocabulary");
  }
  const tightSet = new Set(tightCompetitors);
  tightSet.delete(candidate);
  for (const token of tightSet) {
    if (!Number.isInteger(token) || token < 0 || token >= shadowLogits.length) {
      throw new RangeError(`tight competitor ${token} is invalid`);
    }
  }
  let certificateSlack = Number.POSITIVE_INFINITY;
  let worstCompetitor = null;
  const tightResults = [];
  const tailResults = [];
  for (const token of tightSet) {
    const pairwise = pairwiseUnembeddingBound({
      candidateRow: unembeddingRows[candidate],
      competitorRow: unembeddingRows[token],
      hiddenRadius,
    });
    const marginLower = subtractDown(
      shadowLogits[candidate],
      shadowLogits[token],
    );
    const slackLower = subtractDown(marginLower, pairwise.bound);
    tightResults.push({
      token,
      marginLower,
      bound: pairwise.bound,
      slackLower,
      rowDifferenceNormUpper: pairwise.rowDifferenceNormUpper,
    });
    if (slackLower < certificateSlack) {
      certificateSlack = slackLower;
      worstCompetitor = token;
    }
  }
  const candidateNorm = rowNormUpper(unembeddingRows[candidate]);
  const candidateLower = subtractDown(
    shadowLogits[candidate],
    multiplyUp(candidateNorm, hiddenRadius),
  );
  for (let token = 0; token < shadowLogits.length; token += 1) {
    if (token === candidate || tightSet.has(token)) {
      continue;
    }
    const competitorNorm = rowNormUpper(unembeddingRows[token]);
    const competitorUpper = addUp(
      shadowLogits[token],
      multiplyUp(competitorNorm, hiddenRadius),
    );
    const slackLower = subtractDown(candidateLower, competitorUpper);
    tailResults.push({
      token,
      candidateLower,
      competitorUpper,
      competitorNorm,
      slackLower,
    });
    if (slackLower < certificateSlack) {
      certificateSlack = slackLower;
      worstCompetitor = token;
    }
  }
  return {
    certified: certificateSlack > 0,
    certificateSlack,
    worstCompetitor,
    candidateLower,
    candidateNorm,
    tightResults,
    tailResults,
    tightCompetitorCount: tightSet.size,
    tailCompetitorCount: tailResults.length,
    fullVocabularyCovered:
      tightResults.length + tailResults.length === shadowLogits.length - 1,
    strictInequality: true,
  };
}

export function auditCertificate({
  certificate,
  candidate,
  exactLogits,
}) {
  const exactTarget = greedyArgmax(exactLogits);
  const falseCertificate =
    Boolean(certificate.certified) && candidate !== exactTarget;
  return {
    exactTarget,
    candidateCorrect: candidate === exactTarget,
    falseCertificate,
    sound: !falseCertificate,
  };
}

export function routerTopKCertificate({
  logitIntervals,
  selectedExperts,
}) {
  const intervals = validateIntervals(logitIntervals, "logitIntervals");
  if (!Array.isArray(selectedExperts) || selectedExperts.length === 0) {
    throw new TypeError("selectedExperts must be a non-empty array");
  }
  const selected = new Set(selectedExperts);
  if (selected.size !== selectedExperts.length) {
    throw new RangeError("selectedExperts contains duplicates");
  }
  for (const expert of selected) {
    if (
      !Number.isInteger(expert) ||
      expert < 0 ||
      expert >= intervals.length
    ) {
      throw new RangeError(`selected expert ${expert} is invalid`);
    }
  }
  let minimumSelectedLower = Number.POSITIVE_INFINITY;
  let weakestSelectedExpert = null;
  let maximumOutsideUpper = Number.NEGATIVE_INFINITY;
  let strongestOutsideExpert = null;
  for (let expert = 0; expert < intervals.length; expert += 1) {
    if (selected.has(expert)) {
      if (intervals[expert][0] < minimumSelectedLower) {
        minimumSelectedLower = intervals[expert][0];
        weakestSelectedExpert = expert;
      }
    } else if (intervals[expert][1] > maximumOutsideUpper) {
      maximumOutsideUpper = intervals[expert][1];
      strongestOutsideExpert = expert;
    }
  }
  const boundarySlack = subtractDown(
    minimumSelectedLower,
    maximumOutsideUpper,
  );
  return {
    certified: boundarySlack > 0,
    boundarySlack,
    minimumSelectedLower,
    maximumOutsideUpper,
    weakestSelectedExpert,
    strongestOutsideExpert,
    strictInequality: true,
  };
}
