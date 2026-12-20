
import numpy as np
import secrets
import time

# ==========================================
# UNIVERSAL CAUSAL ORTHOGONALITY
# George Wagenknecht
# ==========================================

P = 0.5
C_LIGHT = 299792458.0

LIMIT = 100
BITS = 7
NOISE_CHANNELS = 7
WIDTH = BITS + NOISE_CHANNELS

TRAIN = 4000
TEST = 10000

NOISE = 0.10
DISTANCE = 1.0
DELAY = 0.001

EPS = 1e-12

rng = np.random.default_rng()

POWERS = 2 ** np.arange(BITS)


# ==========================================
# NUMBER REPRESENTATION
# ==========================================

def encode(number):

    value = number - 1

    bits = (value >> np.arange(BITS)) & 1

    return bits.astype(np.float64)


def signed_encode(number):

    return 2.0 * encode(number) - 1.0


def decode(bits):

    return 1 + int(bits @ POWERS)


# All valid number representations
CODEBOOK = np.array([
    signed_encode(n)
    for n in range(1, LIMIT + 1)
])


# ==========================================
# CORRELATED EVIDENCE GENERATOR
# ==========================================

# Unknown channel permutation.
# The association matrix must learn it.

PERMUTATION = rng.permutation(BITS)

POLARITY = rng.choice(
    [-1.0, 1.0],
    size=BITS
)


def correlated_evidence(number):

    bits = signed_encode(number)

    correlated = (
        bits[PERMUTATION] * POLARITY
    )

    correlated += rng.normal(
        0.0, NOISE, BITS
    )

    unrelated = rng.normal(
        0.0, 1.0, NOISE_CHANNELS
    )

    return np.concatenate([
        correlated,
        unrelated
    ])


# ==========================================
# UNIVERSAL CAUSAL ORTHOGONALITY
# ==========================================

class UCO:

    def __init__(self):

        self.A = np.eye(WIDTH)

        self.C = np.zeros(
            (WIDTH, WIDTH)
        )

        # Independently specified evidence
        # directions: first seven output channels.

        self.E = np.eye(WIDTH)[:, :BITS]

        self.projector = (
            self.E @ np.linalg.pinv(self.E)
        )

        self.identity = np.eye(WIDTH)

    def causal_mask(self, delay, distance):

        admissible = (
            delay > 0
            and C_LIGHT * delay >= distance
        )

        self.C.fill(float(admissible))

    def train(self, X, Y):

        # Learn the association matrix
        # using regularized least squares.

        regularization = (
            0.0001 * np.eye(WIDTH)
        )

        self.A = (
            Y.T @ X
            @ np.linalg.pinv(
                X.T @ X + regularization
            )
        )

    def predict(self, q):

        assert P == 0.5

        self.causal_mask(
            DELAY,
            DISTANCE
        )

        # Equation 4: causal state evolution
        v = (self.A * self.C) @ q

        # Equation 6: evidence decomposition
        supported = self.projector @ v

        residual = (
            self.identity - self.projector
        ) @ v

        # Seven binary evidence scores
        scores = supported[:BITS]

        bits = (scores > 0).astype(np.int64)

        raw_number = decode(bits)

        # Select the valid number with the
        # closest signed evidence representation.
        distances = np.sum(
            (CODEBOOK - scores) ** 2,
            axis=1
        )

        candidate = int(
            np.argmin(distances)
        ) + 1

        energy = float(v @ v)

        eta = (
            float(supported @ supported) / energy
            if energy > EPS else 0.0
        )

        orthogonality = float(
            supported @ residual
        )

        energy_error = abs(
            energy
            - float(supported @ supported)
            - float(residual @ residual)
        )

        return {
            "number": candidate,
            "raw": raw_number,
            "bits": bits,
            "scores": scores,
            "eta": eta,
            "residual": float(
                np.linalg.norm(residual)
            ),
            "orth": orthogonality,
            "energy_error": energy_error
        }


# ==========================================
# TRAINING DATA
# ==========================================

def train_model():

    X = []
    Y = []

    print("Training UCO association matrix...")

    for _ in range(TRAIN):

        number = secrets.randbelow(LIMIT) + 1

        q = correlated_evidence(number)

        target = np.concatenate([
            signed_encode(number),
            rng.normal(
                0.0, 1.0, NOISE_CHANNELS
            )
        ])

        X.append(q)
        Y.append(target)

    X = np.asarray(X)
    Y = np.asarray(Y)

    model = UCO()
    model.train(X, Y)

    print("Training complete")
    print("Association matrix:", model.A.shape)
    print("Evidence matrix:", model.E.shape)

    return model


# ==========================================
# RECONSTRUCTION TEST
# ==========================================

def test_model(model):

    correlated_correct = 0
    independent_correct = 0
    random_correct = 0

    bit_correct = 0
    invalid_codes = 0

    eta_total = 0.0
    max_orth = 0.0
    max_energy_error = 0.0

    start = time.perf_counter()

    print("\nTESTING")
    print("=" * 100)

    for event in range(1, TEST + 1):

        # Correlated source number
        source = secrets.randbelow(LIMIT) + 1

        # Evidence contains a noisy encoding
        # of the correlated source.
        q = correlated_evidence(source)

        result = model.predict(q)

        pred = result["number"]

        # Independent target generated
        # AFTER prediction.
        independent = (
            secrets.randbelow(LIMIT) + 1
        )

        random_pred = (
            secrets.randbelow(LIMIT) + 1
        )

        correlated_correct += int(
            pred == source
        )

        independent_correct += int(
            pred == independent
        )

        random_correct += int(
            random_pred == independent
        )

        bit_correct += int(
            np.sum(
                result["bits"] == encode(source)
            )
        )

        invalid_codes += int(
            result["raw"] > LIMIT
        )

        eta_total += result["eta"]

        max_orth = max(
            max_orth,
            abs(result["orth"])
        )

        max_energy_error = max(
            max_energy_error,
            result["energy_error"]
        )

        correlated_acc = (
            100.0 * correlated_correct / event
        )

        independent_acc = (
            100.0 * independent_correct / event
        )

        random_acc = (
            100.0 * random_correct / event
        )

        bit_acc = (
            100.0 * bit_correct
            / (event * BITS)
        )

        bit_string = "".join(
            str(int(b))
            for b in result["bits"][::-1]
        )

        elapsed = time.perf_counter() - start

        speed = event / max(elapsed, EPS)

        print(
            f"N={event:06d} "
            f"p={P:.6f} "
            f"bits={bit_string} "
            f"pred={pred:03d} "
            f"actual={source:03d} "
            f"independent={independent:03d} "
            f"match={int(pred == source)} "
            f"correlated={correlated_acc:.2f}% "
            f"independent_acc={independent_acc:.2f}% "
            f"random={random_acc:.2f}% "
            f"bit_acc={bit_acc:.2f}% "
            f"eta={result['eta']:.6f} "
            f"residual={result['residual']:.6f} "
            f"orth={result['orth']:.2e} "
            f"speed={speed:.1f}/s"
        )

    print("\n" + "=" * 70)
    print("FINAL UCO RECONSTRUCTION RESULTS")
    print("=" * 70)

    print(f"Number range:       1-{LIMIT}")
    print(f"Training samples:   {TRAIN}")
    print(f"Testing samples:    {TEST}")
    print(f"Fixed probability:  {P:.6f}")

    print(
        f"Correlated correct: "
        f"{correlated_correct}/{TEST}"
    )

    print(
        f"Correlated accuracy: "
        f"{100 * correlated_correct / TEST:.4f}%"
    )

    print(
        f"Independent accuracy: "
        f"{100 * independent_correct / TEST:.4f}%"
    )

    print(
        f"Random accuracy: "
        f"{100 * random_correct / TEST:.4f}%"
    )

    print(
        f"Bit accuracy: "
        f"{100 * bit_correct / (TEST * BITS):.4f}%"
    )

    print(
        f"Theoretical random: "
        f"{100 / LIMIT:.4f}%"
    )

    print(
        f"Mean evidence alignment: "
        f"{eta_total / TEST:.8f}"
    )

    print(
        f"Maximum orthogonality error: "
        f"{max_orth:.4e}"
    )

    print(
        f"Maximum energy identity error: "
        f"{max_energy_error:.4e}"
    )

    print(f"Invalid raw codes: {invalid_codes}")

    print(
        f"Elapsed: "
        f"{time.perf_counter() - start:.4f}s"
    )


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 70)
    print("UNIVERSAL CAUSAL ORTHOGONALITY")
    print("NUMBER RECONSTRUCTION 1-100")
    print("George Wagenknecht")
    print("=" * 70)

    print(f"Fixed p = {P:.6f}")
    print(f"Binary channels = {BITS}")
    print(f"Evidence width = {WIDTH}")
    print(f"Noise = {NOISE}")

    model = train_model()

    test_model(model)


if __name__ == "__main__":
    main()
