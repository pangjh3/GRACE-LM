// SPDX-License-Identifier: Apache-2.0
// Exact uniform draws without replacement. Order inside one view does not
// affect the scatter mask. Rows correspond to independent (layer, KV head) pairs.
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

// Adapted for GRACE-LM. Sampling depends only on absolute position.
// Policy numbers correspond to rotate (0), random (1), and static (2).
extern "C" int grace_schedule(int length, int prefix, int window, int budget, int rows,
                              uint64_t seed, int16_t *out, int policy) {
    if (length > 32768 || prefix > length || budget > prefix || budget < 1 ||
        rows < 1 || window < 1 || policy < 0 || policy > 2) return 1;
    std::vector<int16_t> pool(length), deck(length);
    std::vector<uint8_t> excluded(length);
    std::vector<int> moves(budget);
    for (int i=0; i<length; ++i) pool[i]=i;
    for (int row=0; row<rows; ++row) {
        std::seed_seq init{uint32_t(seed), uint32_t(seed>>32), uint32_t(row)};
        std::mt19937 gen(init);
        int left=0;
        for (int t=prefix; t<length; ++t) {
            int count=std::max(prefix,t-window+1);
            auto dest=out+(int64_t(t-prefix)*rows+row)*budget;
            if (policy==2 && t>prefix) {
                std::copy_n(out+row*budget,budget,dest);
                continue;
            }
            if (policy!=0) {
                // Restore the pool after every independent partial shuffle.
                for (int j=0;j<budget;++j) {
                    int last=count-1-j;
                    moves[j]=std::uniform_int_distribution<int>(0,last)(gen);
                    dest[j]=pool[moves[j]];
                    std::swap(pool[moves[j]],pool[last]);
                }
                for (int j=budget-1;j>=0;--j)
                    std::swap(pool[moves[j]],pool[count-1-j]);
                continue;
            }
            if (left && t-window>=prefix) deck[left++]=t-window;
            int taken = 0;
            if (left < budget) {
                // Finish old cycle. For the first draw of the new cycle,
                // exclude these IDs without charging them to the new cycle.
                while (left) {
                    auto id = deck[--left];
                    dest[taken++] = id;
                    excluded[id] = 1;
                }
                std::copy_n(pool.begin(), count, deck.begin());
                left = count;
            }
            for (int k=taken; k<budget; ++k) {
                int j;
                do {
                    j = std::uniform_int_distribution<int>(0, left-1)(gen);
                } while (excluded[deck[j]]);
                dest[k] = deck[j];
                deck[j] = deck[--left];
            }
            for (int k=0; k<taken; ++k) excluded[dest[k]] = 0;
        }
    }
    return 0;
}
