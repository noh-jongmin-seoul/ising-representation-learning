/* Open-boundary 32x32 Ising sampler with heat-bath sweeps and Wolff updates. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { SIDE = 32, SITES = SIDE * SIDE, CHAINS = 384, SWEEPS = 1024 };
static const int temperatures[] = {150, 190, 210, 220, 227, 235, 250, 300, 350};

static uint64_t next_random(uint64_t *state) {
    uint64_t x = (*state += UINT64_C(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static void wolff(int8_t spins[], int neighbors[][4], uint64_t threshold, uint64_t *rng) {
    int cluster[SITES];
    int first = (int)(next_random(rng) & (SITES - 1));
    int direction = spins[first];
    cluster[0] = first;
    spins[first] = -direction;
    int count = 1;
    for (int k = 0; k < count; k++) {
        const int *n = neighbors[cluster[k]];
        for (int side = 0; side < 4; side++) {
            int next = n[side];
            if (spins[next] == direction && (next_random(rng) >> 11) < threshold) {
                spins[next] = -direction;
                cluster[count++] = next;
            }
        }
    }
}

int main(void) {
    /* Indices 0..1023 are sites. Index 1024 is a fixed zero beyond the boundary. */
    int neighbors[SITES][4], order[SITES];
    int k = 0;
    for (int parity = 0; parity < 2; parity++)
        for (int row = 0; row < SIDE; row++)
            for (int col = 0; col < SIDE; col++) {
                if ((row + col) % 2 != parity) continue;
                int i = row * SIDE + col;
                order[k++] = i;
                neighbors[i][0] = row > 0 ? i - SIDE : SITES;
                neighbors[i][1] = row < SIDE - 1 ? i + SIDE : SITES;
                neighbors[i][2] = col > 0 ? i - 1 : SITES;
                neighbors[i][3] = col < SIDE - 1 ? i + 1 : SITES;
            }

    uint64_t master = UINT64_C(20261209204751);
    for (size_t t = 0; t < sizeof temperatures / sizeof temperatures[0]; t++) {
        uint64_t threshold[9];
        for (int field = -4; field <= 4; field++)
            threshold[field + 4] = (uint64_t)(0x1p53 / (1 + exp(-200.0 * field / temperatures[t])));
        uint64_t bond = (uint64_t)(0x1p53 * (1 - exp(-200.0 / temperatures[t])));
        for (int chain = 0; chain < CHAINS; chain++) {
            uint64_t rng = next_random(&master);
            int8_t spins[SITES + 1] = {0};
            int orientation = next_random(&rng) >> 63 ? 1 : -1;
            for (int i = 0; i < SITES; i++)
                spins[i] = chain % 2 ? orientation : (next_random(&rng) >> 63 ? 1 : -1);
            for (int sweep = 1; sweep <= SWEEPS; sweep++) {
                for (int j = 0; j < SITES; j++) {
                    int i = order[j];
                    const int *n = neighbors[i];
                    int field = spins[n[0]] + spins[n[1]] + spins[n[2]] + spins[n[3]];
                    spins[i] = (next_random(&rng) >> 11) < threshold[field + 4] ? 1 : -1;
                }
                if (sweep % 8 == 0) wolff(spins, neighbors, bond, &rng);
                if (sweep == 768 || sweep == SWEEPS) {
                    uint8_t snapshot[SITES];
                    for (int i = 0; i < SITES; i++) snapshot[i] = spins[i] > 0;
                    if (fwrite(snapshot, 1, SITES, stdout) != SITES) return EXIT_FAILURE;
                }
            }
        }
    }
    return fflush(stdout) == EOF ? EXIT_FAILURE : EXIT_SUCCESS;
}
