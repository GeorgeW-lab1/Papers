
import numpy as np
import math

# ==========================================
# BOUNDED UNIVERSAL CAUSAL ORTHOGONALITY
# George Wagenknecht
# ==========================================

P = 0.5
LIMIT = 100
EPS = 1e-12
TOLERANCE = 1e-7
MAX_SEQUENCE = 100
MAX_PRIME = 10000

TAU = 2.0 * np.pi


# ==========================================
# INTRINSIC BOUNDED DOMAIN
# ==========================================

def bound(n):
    return 1 + ((int(n) - 1) % LIMIT)


def bounded_add(a, b):
    return bound(a + b)


def bounded_multiply(a, b):
    return bound(a * b)


def bounded_power(a, n):
    return bound(pow(int(a), int(n), LIMIT))


def bounded_distance(a, b):
    d = abs(int(a) - int(b)) % LIMIT
    return min(d, LIMIT - d)


# ==========================================
# CIRCULAR ORTHOGONAL REPRESENTATION
# ==========================================

def encode(numbers):

    numbers = np.asarray(numbers, dtype=float)

    theta = TAU * (numbers - 1) / LIMIT

    return np.stack([
        np.cos(theta),
        np.sin(theta)
    ], axis=-1)


def decode(vectors):

    vectors = np.asarray(vectors, dtype=float)

    theta = np.arctan2(
        vectors[..., 1],
        vectors[..., 0]
    )

    indices = np.rint(
        theta * LIMIT / TAU
    ).astype(np.int64)

    return 1 + indices % LIMIT


CODEBOOK = encode(
    np.arange(1, LIMIT + 1)
)


# ==========================================
# BOUNDED MATHEMATICAL FUNCTIONS
# ==========================================

def primes(limit):

    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False

    for n in range(2, math.isqrt(limit) + 1):

        if sieve[n]:
            sieve[n*n::n] = False

    return np.flatnonzero(sieve)


PRIMES = primes(MAX_PRIME)


def fibonacci(n):

    a, b = 0, 1

    for _ in range(n):
        a, b = b, (a + b) % LIMIT

    return bound(a)


def factorial(n):

    value = 1

    for i in range(1, n + 1):
        value = (value * i) % LIMIT

    return bound(value)


def triangular(n):

    return bound(n * (n + 1) // 2)


# ==========================================
# BOUNDED UCO
# ==========================================

class BUCO:

    def __init__(self):

        self.candidates = []
        self.seen = set()

    # ======================================
    # ORTHOGONAL ENERGY
    # ======================================

    def orthogonal_metrics(self, observed, predicted):

        y = encode(observed)
        basis = encode(predicted)

        energy = float(np.sum(y * y))

        denominator = float(
            np.sum(basis * basis)
        )

        coefficient = float(
            np.sum(basis * y)
            / max(denominator, EPS)
        )

        supported = coefficient * basis

        residual = y - supported

        supported_energy = float(
            np.sum(supported * supported)
        )

        residual_energy = float(
            np.sum(residual * residual)
        )

        orthogonality = float(
            np.sum(supported * residual)
        )

        energy_error = abs(
            energy
            - supported_energy
            - residual_energy
        )

        eta = supported_energy / max(
            energy, EPS
        )

        error = math.sqrt(
            residual_energy / max(energy, EPS)
        )

        return {
            "eta": eta,
            "error": error,
            "energy": energy,
            "supported_energy": supported_energy,
            "residual_energy": residual_energy,
            "orthogonality": orthogonality,
            "energy_error": energy_error
        }

    # ======================================
    # EVALUATE BOUNDED ASSOCIATION
    # ======================================

    def evaluate(
        self,
        name,
        prediction,
        known,
        observed,
        complexity
    ):

        prediction = np.asarray(
            prediction,
            dtype=np.int64
        )

        predicted_known = prediction[known]

        metrics = self.orthogonal_metrics(
            observed,
            predicted_known
        )

        distances = np.array([
            bounded_distance(a, b)
            for a, b in zip(
                observed,
                predicted_known
            )
        ])

        matches = int(np.sum(
            predicted_known == observed
        ))

        accuracy = matches / len(observed)

        circular_error = float(
            np.mean(distances)
        )

        score = (
            (1.0 - accuracy)
            + circular_error / LIMIT
            + metrics["error"]
            + 0.001 * complexity
        )

        key = tuple(prediction.tolist())

        if key in self.seen:
            return

        self.seen.add(key)

        self.candidates.append({
            "name": name,
            "sequence": prediction,
            "accuracy": accuracy,
            "matches": matches,
            "circular_error": circular_error,
            "score": score,
            "complexity": complexity,
            **metrics
        })

    # ======================================
    # CONSTANT ASSOCIATIONS
    # ======================================

    def constant(self, length, known, observed):

        for value in range(1, LIMIT + 1):

            prediction = np.full(
                length, value, dtype=np.int64
            )

            self.evaluate(
                f"Constant {value}",
                prediction,
                known,
                observed,
                1
            )

    # ======================================
    # BOUNDED ARITHMETIC
    # ======================================

    def arithmetic(self, length, known, observed):

        x = np.arange(length)

        first_index = np.flatnonzero(known)[0]
        first_value = int(observed[0])

        for step in range(LIMIT):

            start = bound(
                first_value - first_index * step
            )

            prediction = 1 + (
                (start - 1 + step * x) % LIMIT
            )

            self.evaluate(
                f"Arithmetic step={step}",
                prediction,
                known,
                observed,
                2
            )

    # ======================================
    # BOUNDED GEOMETRIC
    # ======================================

    def geometric(self, length, known, observed):

        first_index = np.flatnonzero(known)[0]
        first_value = int(observed[0])

        for ratio in range(2, LIMIT + 1):

            for start in range(1, LIMIT + 1):

                if bound(
                    start * pow(
                        ratio,
                        int(first_index),
                        LIMIT
                    )
                ) != first_value:
                    continue

                prediction = [
                    bound(
                        start * pow(ratio, i, LIMIT)
                    )
                    for i in range(length)
                ]

                self.evaluate(
                    f"Geometric start={start} ratio={ratio}",
                    prediction,
                    known,
                    observed,
                    2
                )

    # ======================================
    # BOUNDED POLYNOMIAL
    # ======================================

    def polynomial(self, length, known, observed):

        full_x = np.arange(length, dtype=float)
        x = full_x[known]

        for degree in range(1, 4):

            if len(x) < degree + 1:
                continue

            A = np.vander(
                x,
                degree + 1,
                increasing=True
            )

            full_A = np.vander(
                full_x,
                degree + 1,
                increasing=True
            )

            if np.linalg.matrix_rank(A) < degree + 1:
                continue

            # Circular evidence reconstruction

            y = encode(observed)

            coefficients = np.linalg.pinv(A) @ y

            reconstructed = full_A @ coefficients

            norms = np.linalg.norm(
                reconstructed,
                axis=1
            )

            # Zero vectors have no defined angle.

            if np.any(norms < EPS):
                continue

            reconstructed /= norms[:, None]

            prediction = decode(reconstructed)

            self.evaluate(
                f"Circular polynomial degree={degree}",
                prediction,
                known,
                observed,
                degree + 1
            )

            # Modular polynomial hypothesis

            scalar_coefficients = (
                np.linalg.pinv(A) @ observed
            )

            scalar_prediction = (
                full_A @ scalar_coefficients
            )

            prediction = [
                bound(round(v))
                for v in scalar_prediction
            ]

            self.evaluate(
                f"Modular polynomial degree={degree}",
                prediction,
                known,
                observed,
                degree + 1
            )

    # ======================================
    # BOUNDED MATHEMATICAL TEMPLATES
    # ======================================

    def templates(self, length, known, observed):

        for offset in range(LIMIT):

            indices = range(
                offset,
                offset + length
            )

            templates = {
                "Fibonacci": [
                    fibonacci(n)
                    for n in indices
                ],

                "Factorial": [
                    factorial(n)
                    for n in indices
                ],

                "Triangular": [
                    triangular(n)
                    for n in indices
                ],

                "Prime": [
                    bound(PRIMES[n])
                    for n in indices
                ],

                "Square": [
                    bounded_power(n, 2)
                    for n in indices
                ],

                "Cube": [
                    bounded_power(n, 3)
                    for n in indices
                ]
            }

            for name, prediction in templates.items():

                self.evaluate(
                    f"{name} offset={offset}",
                    prediction,
                    known,
                    observed,
                    1
                )

    # ======================================
    # BOUNDED ALTERNATING ASSOCIATIONS
    # ======================================

    def alternating(self, length, known, observed):

        x = np.arange(length)

        sequence = np.zeros(
            length,
            dtype=np.int64
        )

        known_indices = x[known]

        for parity in (0, 1):

            mask = known_indices % 2 == parity

            positions = known_indices[mask] // 2
            values = observed[mask]

            if len(values) < 2:
                return

            best_error = float("inf")
            best_prediction = None

            full_positions = (
                x[x % 2 == parity] // 2
            )

            for step in range(LIMIT):

                start = bound(
                    int(values[0])
                    - int(positions[0]) * step
                )

                fitted = 1 + (
                    (start - 1 + positions * step)
                    % LIMIT
                )

                error = sum(
                    bounded_distance(a, b)
                    for a, b in zip(values, fitted)
                )

                if error < best_error:

                    best_error = error

                    best_prediction = 1 + (
                        (
                            start - 1
                            + full_positions * step
                        ) % LIMIT
                    )

            sequence[x % 2 == parity] = (
                best_prediction
            )

        self.evaluate(
            "Bounded alternating arithmetic",
            sequence,
            known,
            observed,
            4
        )

    # ======================================
    # SOLVER
    # ======================================

    def solve(self, sequence):

        assert P == 0.5

        self.candidates = []
        self.seen = set()

        if not 4 <= len(sequence) <= MAX_SEQUENCE:
            raise ValueError("Invalid sequence length.")

        known = np.array([
            n is not None
            for n in sequence
        ])

        values = [
            n for n in sequence
            if n is not None
        ]

        if any(
            not isinstance(n, (int, np.integer))
            or not 1 <= n <= LIMIT
            for n in values
        ):
            raise ValueError("Invalid domain value.")

        observed = np.array(
            values,
            dtype=np.int64
        )

        if len(observed) < 3:
            return []

        length = len(sequence)

        self.constant(length, known, observed)

        self.templates(length, known, observed)

        self.arithmetic(length, known, observed)

        self.geometric(length, known, observed)

        self.polynomial(length, known, observed)

        self.alternating(length, known, observed)

        self.candidates.sort(
            key=lambda r: r["score"]
        )

        return self.candidates


# ==========================================
# DISPLAY
# ==========================================

def display(sequence, results):

    if not results:

        print("Insufficient evidence.")
        return

    missing = [
        i for i, n in enumerate(sequence)
        if n is None
    ]

    print("\n" + "=" * 70)
    print("BOUNDED UCO RECONSTRUCTION")
    print("=" * 70)

    print(f"Numerical domain: 1-{LIMIT}")
    print(f"Fixed probability: {P:.6f}")
    print(f"Candidate associations: {len(results)}")

    for rank, result in enumerate(results[:5], 1):

        prediction = result["sequence"]

        reconstructed = [
            prediction[i] if n is None else n
            for i, n in enumerate(sequence)
        ]

        print(f"\nCandidate #{rank}")

        print(
            "Association:",
            result["name"]
        )

        print(
            "Sequence:",
            ", ".join(map(str, reconstructed))
        )

        for i in missing:

            print(
                f"Missing position {i+1}:",
                prediction[i]
            )

        print(
            f"Known evidence accuracy: "
            f"{result['accuracy'] * 100:.4f}%"
        )

        print(
            f"Evidence alignment: "
            f"{result['eta']:.10f}"
        )

        print(
            f"Residual error: "
            f"{result['error']:.8e}"
        )

        print(
            f"Circular error: "
            f"{result['circular_error']:.8f}"
        )

        print(
            f"Orthogonality: "
            f"{result['orthogonality']:.8e}"
        )

        print(
            f"Residual energy: "
            f"{result['residual_energy']:.8e}"
        )

        print(
            f"Energy conservation error: "
            f"{result['energy_error']:.8e}"
        )

        print(
            f"Selection score: "
            f"{result['score']:.10f}"
        )

    best = results[0]

    print("\n" + "=" * 70)
    print("SELECTED ASSOCIATION:", best["name"])

    print(
        "MISSING NUMBERS:",
        ", ".join(
            str(best["sequence"][i])
            for i in missing
        )
    )

    print(
        "DOMAIN VALID:",
        bool(np.all(
            (best["sequence"] >= 1)
            & (best["sequence"] <= LIMIT)
        ))
    )

    alternatives = [
        result for result in results
        if result["accuracy"] == 1.0
        and any(
            result["sequence"][i]
            != best["sequence"][i]
            for i in missing
        )
    ]

    if best["accuracy"] != 1.0:

        print(
            "WARNING: No exact association found."
        )

    elif alternatives:

        print(
            "WARNING: Multiple exact associations "
            "produce different missing values."
        )

    else:

        print(
            "Exact association found within "
            "the tested model families."
        )

    print("=" * 70)


# ==========================================
# INTERACTIVE SOLVER
# ==========================================

def main():

    model = BUCO()

    print("=" * 70)
    print("BOUNDED UNIVERSAL CAUSAL ORTHOGONALITY")
    print("George Wagenknecht")
    print("=" * 70)

    print(f"Intrinsic numerical states: {LIMIT}")
    print("Topology: Circular modular")
    print("Fixed P:", P)
    print("Enter ? for missing numbers.")
    print("Example: 80, 90, 100, ?, 20")
    print("Enter Q to quit.")

    while True:

        entry = input("\nSequence: ").strip()

        if entry.lower() == "q":
            break

        try:

            sequence = [
                None if n.strip() == "?"
                else int(n.strip())
                for n in entry.split(",")
            ]

            if not 4 <= len(sequence) <= MAX_SEQUENCE:

                print("Enter 4-100 sequence positions.")
                continue

            if None not in sequence:

                print("Include at least one ?.")
                continue

            if any(
                not 1 <= n <= LIMIT
                for n in sequence
                if n is not None
            ):

                print("Enter states from 1 to 100.")
                continue

            results = model.solve(sequence)

            display(sequence, results)

        except (ValueError, OverflowError) as e:

            print("Invalid sequence:", e)

        except KeyboardInterrupt:

            break


if __name__ == "__main__":
    main()
