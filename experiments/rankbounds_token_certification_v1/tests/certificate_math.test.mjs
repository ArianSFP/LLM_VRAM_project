import assert from "node:assert/strict";

import {
  addDown,
  addUp,
  auditCertificate,
  buildOrthonormalBasis,
  certifyPairwiseMargins,
  certifyVocabularyL2,
  checkOrthonormalBasis,
  coefficientErrorBound,
  directionalTailBound,
  exactTopK,
  expIntervalNonpositive,
  greedyArgmax,
  intervalAdd,
  intervalContains,
  intervalDivide,
  intervalMultiply,
  intervalSubtract,
  makeInterval,
  nextDown,
  nextUp,
  pairwiseUnembeddingBound,
  productInterval,
  projectionCoefficientErrorBound,
  rmsNormCoordinateIntervals,
  rmsNormL2Bound,
  rmsNormL2CoordinateIntervals,
  rmsNormPoint,
  routedAggregateCoordinateIntervals,
  routedAggregateL2Bound,
  routerTopKCertificate,
  siluInterval,
  siluStationaryPointInterval,
} from "../src/certificate_math.mjs";

const cases = [];

function test(name, body) {
  cases.push({ name, body });
}

function dot(left, right) {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

function matVec(matrix, vector) {
  return matrix.map((row) => dot(row, vector));
}

function transposeMatVec(matrix, vector) {
  return matrix[0].map((_, column) =>
    matrix.reduce(
      (sum, row, rowIndex) => sum + row[column] * vector[rowIndex],
      0,
    ),
  );
}

function projectComplement(vector, basis) {
  const result = [...vector];
  for (const column of basis) {
    const coefficient = dot(column, vector);
    for (let index = 0; index < result.length; index += 1) {
      result[index] -= column[index] * coefficient;
    }
  }
  return result;
}

function norm(vector) {
  return Math.hypot(...vector);
}

function silu(value) {
  if (value >= 0) {
    return value / (1 + Math.exp(-value));
  }
  const exponential = Math.exp(value);
  return value * exponential / (1 + exponential);
}

function assertIntervalContains(valueInterval, value, label = "interval") {
  assert.ok(
    intervalContains(valueInterval, value),
    `${label} [${valueInterval}] does not contain ${value}`,
  );
}

test("outward scalar primitives enclose exact controlled arithmetic", () => {
  assert.ok(nextDown(1) < 1);
  assert.ok(nextUp(1) > 1);
  assert.equal(nextUp(Number.POSITIVE_INFINITY), Number.POSITIVE_INFINITY);
  assert.equal(nextDown(Number.NEGATIVE_INFINITY), Number.NEGATIVE_INFINITY);
  assert.ok(addDown(0.1, 0.2) <= 0.3);
  assert.ok(addUp(0.1, 0.2) >= 0.3);
  assertIntervalContains(
    intervalAdd(makeInterval(0.1, 0.1), makeInterval(0.2, 0.2)),
    0.1 + 0.2,
  );
  assertIntervalContains(
    intervalSubtract(makeInterval(0.1, 0.1), makeInterval(0.2, 0.2)),
    0.1 - 0.2,
  );
  assertIntervalContains(
    intervalMultiply(makeInterval(-2, 3), makeInterval(-5, 7)),
    -15,
  );
  assertIntervalContains(
    intervalDivide(makeInterval(-2, 3), makeInterval(4, 5)),
    0.75,
  );
});

test("orthonormal basis construction is deterministic and reorthogonalized", () => {
  const directions = [
    [1, 2, 0, -1],
    [1, 1, 3, 0],
    [0.2, -0.1, 0.4, 2],
  ];
  const first = buildOrthonormalBasis(directions);
  const second = buildOrthonormalBasis(directions);
  assert.deepEqual(first, second);
  const check = checkOrthonormalBasis(first);
  assert.equal(check.rank, 3);
  assert.ok(check.maximumAbsoluteGramError < 5e-16);
  for (let left = 0; left < first.length; left += 1) {
    for (let right = 0; right < first.length; right += 1) {
      const target = left === right ? 1 : 0;
      assert.ok(Math.abs(dot(first[left], first[right]) - target) < 8e-16);
    }
  }
  assert.throws(
    () => buildOrthonormalBasis([[1, 0], [2, 0]]),
    /linearly dependent/,
  );
});

test("directional Cauchy-Schwarz tail bound contains the actual scalar", () => {
  const residual = [
    [0.5, -1.0, 0.25, 0.75],
    [-0.2, 0.4, 1.2, -0.1],
    [1.1, 0.3, -0.7, 0.2],
  ];
  const a = [0.8, -0.3, 0.5];
  const x = [1.2, -0.4, 0.7, 0.2];
  const basis = buildOrthonormalBasis([
    [1, 0.2, -0.1, 0.3],
    [0.1, 1, 0.4, -0.2],
  ]);
  const result = directionalTailBound({ residual, a, x, basis });
  const qx = projectComplement(x, basis);
  const actual = Math.abs(dot(a, matVec(residual, qx)));
  assert.ok(result.bound >= actual);
  assert.ok(result.tailProduct > 0);
  assert.ok(result.defectContribution >= 0);

  const rankZero = directionalTailBound({
    residual,
    a,
    x,
    basis: [],
  });
  const actualRankZero = Math.abs(dot(a, matVec(residual, x)));
  assert.ok(rankZero.bound >= actualRankZero);
});

test("coefficient quantization error is bounded in sensitivity directions", () => {
  const sensitivity = [2, -0.5, 1.25];
  const radii = [0.1, 0.2, 0.04];
  const errors = [0.08, -0.19, 0.03];
  const result = coefficientErrorBound({
    sensitivity,
    errorRadii: radii,
  });
  assert.ok(result.bound >= Math.abs(dot(sensitivity, errors)));

  const residual = [
    [1, -0.5, 0.25],
    [0.4, 0.7, -0.2],
  ];
  const a = [0.3, -0.8];
  const basis = buildOrthonormalBasis([
    [1, 0.2, 0],
    [0.1, 1, 0.3],
  ]);
  const projected = projectionCoefficientErrorBound({
    residual,
    a,
    basis,
    errorRadii: [0.02, 0.03],
  });
  const v = transposeMatVec(residual, a);
  const exactSensitivity = basis.map((column) => dot(column, v));
  const exactError = Math.abs(
    exactSensitivity[0] * 0.019 - exactSensitivity[1] * 0.025,
  );
  assert.ok(projected.bound >= exactError);
});

test("RMSNorm L2 Lipschitz ball bound contains exhaustive controlled samples", () => {
  const center = [0.7, -1.1, 0.4];
  const radius = 0.45;
  const gamma = [1.2, -0.8, 0.5];
  const epsilon = 1e-5;
  const result = rmsNormL2Bound({ center, radius, gamma, epsilon });
  const centerOutput = rmsNormPoint(center, gamma, epsilon);
  let samples = 0;
  for (let i = -8; i <= 8; i += 1) {
    for (let j = -8; j <= 8; j += 1) {
      for (let k = -8; k <= 8; k += 1) {
        const delta = [
          radius * i / 8,
          radius * j / 8,
          radius * k / 8,
        ];
        if (norm(delta) > radius + 1e-15) {
          continue;
        }
        const point = center.map((value, index) => value + delta[index]);
        const output = rmsNormPoint(point, gamma, epsilon);
        const outputError = norm(
          output.map((value, index) => value - centerOutput[index]),
        );
        assert.ok(
          outputError <= result.outputRadius,
          `${outputError} > ${result.outputRadius}`,
        );
        samples += 1;
      }
    }
  }
  assert.ok(samples > 2000);
  assert.ok(result.denominatorLower >= Math.sqrt(epsilon));
});

test("RMSNorm coordinate box intervals contain a controlled grid", () => {
  const inputIntervals = [
    [-0.8, 0.3],
    [0.5, 1.1],
    [-0.4, -0.1],
  ];
  const gamma = [1.2, -0.7, 0.4];
  const epsilon = 1e-4;
  const bounded = rmsNormCoordinateIntervals({
    inputIntervals,
    gamma,
    epsilon,
  });
  for (let i = 0; i <= 8; i += 1) {
    for (let j = 0; j <= 8; j += 1) {
      for (let k = 0; k <= 8; k += 1) {
        const point = [
          inputIntervals[0][0] +
            (inputIntervals[0][1] - inputIntervals[0][0]) * i / 8,
          inputIntervals[1][0] +
            (inputIntervals[1][1] - inputIntervals[1][0]) * j / 8,
          inputIntervals[2][0] +
            (inputIntervals[2][1] - inputIntervals[2][0]) * k / 8,
        ];
        const output = rmsNormPoint(point, gamma, epsilon);
        output.forEach((value, index) =>
          assertIntervalContains(
            bounded.outputIntervals[index],
            value,
            `coordinate ${index}`,
          ),
        );
      }
    }
  }
});

test("RMSNorm L2-derived coordinate intervals contain ball samples", () => {
  const center = [0.4, -0.2];
  const radius = 0.3;
  const gamma = [1.1, 0.8];
  const epsilon = 2e-5;
  const bounded = rmsNormL2CoordinateIntervals({
    center,
    radius,
    gamma,
    epsilon,
  });
  for (let i = -20; i <= 20; i += 1) {
    for (let j = -20; j <= 20; j += 1) {
      const delta = [radius * i / 20, radius * j / 20];
      if (norm(delta) > radius + 1e-15) {
        continue;
      }
      const point = center.map((value, index) => value + delta[index]);
      const output = rmsNormPoint(point, gamma, epsilon);
      output.forEach((value, index) =>
        assertIntervalContains(bounded.outputIntervals[index], value),
      );
    }
  }
});

test("certified exponential encloses reference values on its domain", () => {
  for (const value of [0, -1e-8, -0.1, -0.7, -2, -10, -100, -700]) {
    assertIntervalContains(
      expIntervalNonpositive(value),
      Math.exp(value),
      `exp(${value})`,
    );
  }
});

test("SiLU intervals include endpoints and the negative stationary minimum", () => {
  const stationary = siluStationaryPointInterval();
  assert.ok(stationary[0] < -1.278 && stationary[1] > -1.279);
  const intervals = [
    [-6, -3],
    [-3, -0.5],
    [-1.4, -1.2],
    [-2, 2],
    [0.1, 5],
  ];
  for (const inputInterval of intervals) {
    const outputInterval = siluInterval(inputInterval);
    for (let step = 0; step <= 2000; step += 1) {
      const value =
        inputInterval[0] +
        (inputInterval[1] - inputInterval[0]) * step / 2000;
      assertIntervalContains(
        outputInterval,
        silu(value),
        `SiLU ${inputInterval}`,
      );
    }
  }
  const crossing = siluInterval([-3, -0.5]);
  assert.ok(crossing[0] < silu(-3));
  assert.ok(crossing[0] < silu(-0.5));
  assert.ok(crossing[0] <= silu(-1.2784645427610737));
});

test("product intervals consider all endpoint products", () => {
  const result = productInterval([-2, 3], [-4, 5]);
  assert.ok(result[0] <= -12);
  assert.ok(result[1] >= 15);
  for (const left of [-2, 3]) {
    for (const right of [-4, 5]) {
      assertIntervalContains(result, left * right);
    }
  }
});

test("routed aggregate L2 and coordinate bounds contain controlled errors", () => {
  const weights = [0.7, -0.2, 0.1];
  const errors = [
    [0.03, -0.04],
    [-0.02, 0.01],
    [0.05, 0.02],
  ];
  const radii = errors.map(norm);
  const l2 = routedAggregateL2Bound({
    weights,
    expertErrorRadii: radii,
  });
  const actual = [0, 1].map((coordinate) =>
    weights.reduce(
      (sum, weight, expert) =>
        sum + weight * errors[expert][coordinate],
      0,
    ),
  );
  assert.ok(l2.bound >= norm(actual));

  const coordinate = routedAggregateCoordinateIntervals({
    weightIntervals: [[0.6, 0.7], [-0.2, -0.1]],
    expertOutputIntervals: [
      [[1, 2], [-1, 0]],
      [[-3, -2], [0.5, 1.5]],
    ],
  });
  for (const w0 of [0.6, 0.7]) {
    for (const w1 of [-0.2, -0.1]) {
      for (const y00 of [1, 2]) {
        for (const y10 of [-3, -2]) {
          assertIntervalContains(coordinate[0], w0 * y00 + w1 * y10);
        }
      }
    }
  }
});

test("pairwise unembedding bound contains all tested L2 perturbations", () => {
  const candidateRow = [1, -0.4, 0.2];
  const competitorRow = [-0.3, 0.5, 0.7];
  const hiddenRadius = 0.2;
  const result = pairwiseUnembeddingBound({
    candidateRow,
    competitorRow,
    hiddenRadius,
  });
  const difference = candidateRow.map(
    (value, index) => value - competitorRow[index],
  );
  for (const direction of [
    [1, 0, 0],
    [0, -1, 0],
    [1, 2, -1],
    difference,
  ]) {
    const perturbation = direction.map(
      (value) => value * hiddenRadius / norm(direction),
    );
    assert.ok(Math.abs(dot(difference, perturbation)) <= result.bound);
  }
});

test("full-vocabulary tail catches a dangerous non-tight competitor", () => {
  const shadowLogits = [3, 2.3, 1.9, 2.8];
  const unembeddingRows = [
    [1, 0],
    [0.2, 0.1],
    [0, 0.2],
    [-4, 0],
  ];
  const blocked = certifyVocabularyL2({
    shadowLogits,
    unembeddingRows,
    candidate: 0,
    hiddenRadius: 0.1,
    tightCompetitors: [1],
  });
  assert.equal(blocked.fullVocabularyCovered, true);
  assert.equal(blocked.certified, false);
  assert.equal(blocked.worstCompetitor, 3);
  assert.ok(blocked.tailResults.some((entry) => entry.token === 3));

  const repaired = certifyVocabularyL2({
    shadowLogits: [3.5, 2.3, 1.9, 2.8],
    unembeddingRows,
    candidate: 0,
    hiddenRadius: 0.05,
    tightCompetitors: [1, 3],
  });
  assert.equal(repaired.certified, true);
  assert.ok(repaired.certificateSlack > 0);
});

test("greedy ties and token certificates use strict deterministic handling", () => {
  assert.equal(greedyArgmax([2, 2, 1]), 0);
  assert.deepEqual(exactTopK([2, 2, 1], 2), [0, 1]);
  const tied = certifyPairwiseMargins({
    shadowLogits: [2, 2, 1],
    candidate: 0,
    marginBounds: [0, 0, 0],
  });
  assert.equal(tied.certified, false);
  assert.ok(tied.certificateSlack <= 0);
  const positive = certifyPairwiseMargins({
    shadowLogits: [2, 1.5, 1],
    candidate: 0,
    marginBounds: [0, 0.4, 0.9],
  });
  assert.equal(positive.certified, true);
});

test("certificate audit rejects a certified wrong shadow candidate", () => {
  const purported = {
    certified: true,
    certificateSlack: 0.1,
  };
  const audit = auditCertificate({
    certificate: purported,
    candidate: 1,
    exactLogits: [3, 2, 1],
  });
  assert.equal(audit.falseCertificate, true);
  assert.equal(audit.sound, false);
});

test("router top-k certificate requires strict separation", () => {
  const certified = routerTopKCertificate({
    logitIntervals: [
      [3.0, 3.1],
      [2.5, 2.6],
      [2.0, 2.4],
      [1.8, 2.2],
    ],
    selectedExperts: [0, 1],
  });
  assert.equal(certified.certified, true);
  assert.ok(certified.boundarySlack > 0);

  const ambiguous = routerTopKCertificate({
    logitIntervals: [
      [3.0, 3.1],
      [2.3, 2.5],
      [2.4, 2.6],
      [1.8, 2.2],
    ],
    selectedExperts: [0, 1],
  });
  assert.equal(ambiguous.certified, false);
  assert.equal(ambiguous.weakestSelectedExpert, 1);
  assert.equal(ambiguous.strongestOutsideExpert, 2);

  const tie = routerTopKCertificate({
    logitIntervals: [[2, 2], [1, 1], [1, 1]],
    selectedExperts: [0, 1],
  });
  assert.equal(tie.certified, false);
});

test("progressive uncertainty can certify later while rank-zero remains ambiguous", () => {
  const shadowLogits = [2, 1.7, 0.5];
  const rows = [[1, 0], [-1, 0], [0, 1]];
  const rankZero = certifyVocabularyL2({
    shadowLogits,
    unembeddingRows: rows,
    candidate: 0,
    hiddenRadius: 0.2,
    tightCompetitors: [1],
  });
  const laterRank = certifyVocabularyL2({
    shadowLogits,
    unembeddingRows: rows,
    candidate: 0,
    hiddenRadius: 0.1,
    tightCompetitors: [1],
  });
  assert.equal(rankZero.certified, false);
  assert.equal(laterRank.certified, true);
});

export async function runFocusedMathTests() {
  const results = [];
  const failures = [];
  for (const { name, body } of cases) {
    const started = Date.now();
    try {
      await body();
      results.push({ name, status: "passed", elapsedMs: Date.now() - started });
    } catch (error) {
      const failure = {
        name,
        status: "failed",
        elapsedMs: Date.now() - started,
        message: error?.stack ?? String(error),
      };
      results.push(failure);
      failures.push(failure);
    }
  }
  const summary = {
    tests: results.length,
    passed: results.length - failures.length,
    failed: failures.length,
    results,
  };
  if (failures.length > 0) {
    throw new AggregateError(
      failures.map((failure) => new Error(failure.message)),
      JSON.stringify(summary, null, 2),
    );
  }
  return summary;
}

