/*****************************************************************************
 * Copyright (C) 2026 MulticoreWare, Inc
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02111, USA.
 *
 * This program is also available under a commercial proprietary license.
 * For more information, contact us at license @ x265.com.
 *****************************************************************************/

// SAO statistics for blocks where every difference between source and reconstruction fits in 8 bits, which is
// nearly always the case. One SDOT then sums 16 differences for a class. Other blocks use the Neon version.

#include "sao-prim.h"
#include "sao.h"
#include <arm_neon.h>

using namespace X265_NS;

namespace {

// Tracks whether all differences fit in 8 bits. The caller starts again with the Neon version if not.
struct DiffRange
{
    uint16x8_t maxBiased;

    DiffRange() : maxBiased(vdupq_n_u16(0)) {}

    // Returns 16 differences as bytes.
    inline int8x16_t load(const int16_t *diff)
    {
        const uint16x8_t lo = vreinterpretq_u16_s16(vld1q_s16(diff));
        const uint16x8_t hi = vreinterpretq_u16_s16(vld1q_s16(diff + 8));
        maxBiased = vmaxq_u16(maxBiased, vaddq_u16(lo, vdupq_n_u16(128)));
        maxBiased = vmaxq_u16(maxBiased, vaddq_u16(hi, vdupq_n_u16(128)));
        return vuzp1q_s8(vreinterpretq_s8_u16(lo), vreinterpretq_s8_u16(hi));
    }

    inline bool fitsInt8() const { return vmaxvq_u16(maxBiased) < 256; }
};

// All ones for the lanes at or past rem.
inline uint8x16_t inactiveLanes(int rem)
{
    static const int8_t indices[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    return vcgeq_s8(vld1q_s8(indices), vdupq_n_s8((int8_t)rem));
}

// Count and difference sum of the edge types -2 to 2. A comparison gives -1 for a match, so both are negated.
struct EdgeStats
{
    int32x4_t stats[5];
    int16x8_t count[5];
    int8x16_t rowCount[5];
    DiffRange range;

    EdgeStats()
    {
        for (int i = 0; i < 5; i++)
        {
            stats[i] = vdupq_n_s32(0);
            count[i] = vdupq_n_s16(0);
            rowCount[i] = vdupq_n_s8(0);
        }
    }

    inline void add(int8x16_t edgeType, const int16_t *diff, int rem)
    {
        // Moves the inactive lanes out of the range of the edge types, whatever they hold.
        if (rem < 16)
            edgeType = vbslq_s8(inactiveLanes(rem), vdupq_n_s8(8), edgeType);
        const int8x16_t d = range.load(diff);
        for (int i = 0; i < 5; i++)
        {
            const int8x16_t mask = vreinterpretq_s8_u8(vceqq_s8(edgeType, vdupq_n_s8((int8_t)(i - 2))));
            stats[i] = vdotq_s32(stats[i], d, mask);
            rowCount[i] = vaddq_s8(rowCount[i], mask);
        }
    }

    inline void endRow()
    {
        for (int i = 0; i < 5; i++)
        {
            count[i] = vpadalq_s8(count[i], rowCount[i]);
            rowCount[i] = vdupq_n_s8(0);
        }
    }

    // Returns false, and stores nothing, if a difference was too large.
    inline bool store(int32_t *dstStats, int32_t *dstCount) const
    {
        if (!range.fitsInt8())
            return false;

        for (int i = 0; i < 5; i++)
        {
            dstStats[SAO::s_eoTable[i]] -= vaddvq_s32(stats[i]);
            dstCount[SAO::s_eoTable[i]] -= vaddlvq_s16(count[i]);
        }
        return true;
    }
};

// Negates the signs of the row above, so that they can be subtracted.
inline void negateSigns(int8_t *sign, int endX)
{
    for (int x = 0; x < endX; x += 16)
        vst1q_s8(sign + x, vnegq_s8(vld1q_s8(sign + x)));
}

void saoCuStatsBO_neon_dotprod(const int16_t *diff, const pixel *rec, intptr_t stride, int endX, int endY,
                               int32_t *stats, int32_t *count)
{
    enum { BANDS_PER_PASS = 4, MAX_PASSES = 4, VECTORS = MAX_CU_SIZE * MAX_CU_SIZE / 16 };

    ALIGN_VAR_16(uint8_t, band[VECTORS * 16]);
    ALIGN_VAR_16(int8_t, diff8[VECTORS * 16]);
    uint8x16_t minBand = vdupq_n_u8(255), maxBand = vdupq_n_u8(0);
    DiffRange range;
    int n = 0;

    const int16_t *diffRow = diff;
    const pixel *recRow = rec;
    for (int y = 0; y < endY; y++, diffRow += MAX_CU_SIZE, recRow += stride)
    {
        for (int x = 0; x < endX; x += 16, n++)
        {
#if HIGH_BIT_DEPTH
            uint8x16_t b = vcombine_u8(vshrn_n_u16(vld1q_u16(recRow + x), X265_DEPTH - SAO::SAO_BO_BITS),
                                       vshrn_n_u16(vld1q_u16(recRow + x + 8), X265_DEPTH - SAO::SAO_BO_BITS));
#else
            uint8x16_t b = vshrq_n_u8(vld1q_u8(recRow + x), X265_DEPTH - SAO::SAO_BO_BITS);
#endif
            if (endX - x < 16)
            {
                const uint8x16_t inactive = inactiveLanes(endX - x);
                maxBand = vmaxq_u8(maxBand, vbicq_u8(b, inactive));
                b = vorrq_u8(b, inactive);
            }
            else
                maxBand = vmaxq_u8(maxBand, b);
            minBand = vminq_u8(minBand, b);
            vst1q_u8(band + 16 * n, b);
            vst1q_s8(diff8 + 16 * n, range.load(diffRow + x));
        }
    }

    const int first = vminvq_u8(minBand), last = vmaxvq_u8(maxBand);

    // With many bands the scalar version is faster.
    if (last - first >= BANDS_PER_PASS * MAX_PASSES || !range.fitsInt8())
        return saoCuStatsBO_neon(diff, rec, stride, endX, endY, stats, count);

    for (int b = first; b <= last; b += BANDS_PER_PASS)
    {
        int32x4_t sum[BANDS_PER_PASS];
        int32_t total[BANDS_PER_PASS] = { 0 };
        for (int k = 0; k < BANDS_PER_PASS; k++)
            sum[k] = vdupq_n_s32(0);

        for (int i = 0; i < n;)
        {
            // An 8 bit counter holds up to 255 vectors.
            const int end = X265_MIN(n, i + 128);
            uint8x16_t num[BANDS_PER_PASS];
            for (int k = 0; k < BANDS_PER_PASS; k++)
                num[k] = vdupq_n_u8(0);

            for (; i < end; i++)
            {
                const uint8x16_t v = vld1q_u8(band + 16 * i);
                const int8x16_t d = vld1q_s8(diff8 + 16 * i);
                for (int k = 0; k < BANDS_PER_PASS; k++)
                {
                    const uint8x16_t mask = vceqq_u8(v, vdupq_n_u8((uint8_t)(b + k)));
                    sum[k] = vdotq_s32(sum[k], d, vreinterpretq_s8_u8(mask));
                    num[k] = vsubq_u8(num[k], mask);
                }
            }

            for (int k = 0; k < BANDS_PER_PASS; k++)
                total[k] += vaddlvq_u8(num[k]);
        }

        for (int k = 0; k < BANDS_PER_PASS && b + k <= last; k++)
        {
            stats[b + k] -= vaddvq_s32(sum[k]);
            count[b + k] += total[k];
        }
    }
}

void saoCuStatsE0_neon_dotprod(const int16_t *diff, const pixel *rec, intptr_t stride, int endX, int endY,
                               int32_t *stats, int32_t *count)
{
    const int16_t *const diffStart = diff;
    const pixel *const recStart = rec;

    EdgeStats edge;
    for (int y = 0; y < endY; y++, diff += MAX_CU_SIZE, rec += stride)
    {
        // The negated left sign of a pixel is the right sign of the previous one.
        int8x16_t prevRight = vdupq_n_s8(x265_signOf(rec[-1] - rec[0]));
        for (int x = 0; x < endX; x += 16)
        {
            const int8x16_t signRight = signOf_neon(rec + x, rec + x + 1);
            edge.add(vsubq_s8(signRight, vextq_s8(prevRight, signRight, 15)), diff + x, endX - x);
            prevRight = signRight;
        }
        edge.endRow();
    }
    if (!edge.store(stats, count))
        saoCuStatsE0_neon(diffStart, recStart, stride, endX, endY, stats, count);
}

void saoCuStatsE1_neon_dotprod(const int16_t *diff, const pixel *rec, intptr_t stride, int8_t *upBuff1, int endX,
                               int endY, int32_t *stats, int32_t *count)
{
    const int16_t *const diffStart = diff;
    const pixel *const recStart = rec;
    int8_t signStart[MAX_CU_SIZE + 16];
    memcpy(signStart, upBuff1, endX);

    EdgeStats edge;
    negateSigns(upBuff1, endX);
    for (int y = 0; y < endY; y++, diff += MAX_CU_SIZE, rec += stride)
    {
        for (int x = 0; x < endX; x += 16)
        {
            const int8x16_t signDown = signOf_neon(rec + x, rec + x + stride);
            edge.add(vsubq_s8(signDown, vld1q_s8(upBuff1 + x)), diff + x, endX - x);
            vst1q_s8(upBuff1 + x, signDown);
        }
        edge.endRow();
    }
    if (!edge.store(stats, count))
        saoCuStatsE1_neon(diffStart, recStart, stride, signStart, endX, endY, stats, count);
}

void saoCuStatsE2_neon_dotprod(const int16_t *diff, const pixel *rec, intptr_t stride, int8_t *upBuff1,
                               int8_t *upBufft, int endX, int endY, int32_t *stats, int32_t *count)
{
    const int16_t *const diffStart = diff;
    const pixel *const recStart = rec;
    int8_t signStart[MAX_CU_SIZE + 16];
    memcpy(signStart, upBuff1, endX);

    EdgeStats edge;
    negateSigns(upBuff1, endX);
    for (int y = 0; y < endY; y++, diff += MAX_CU_SIZE, rec += stride)
    {
        upBufft[0] = x265_signOf(rec[-1] - rec[stride]);
        for (int x = 0; x < endX; x += 16)
        {
            const int8x16_t signDown = signOf_neon(rec + x, rec + x + stride + 1);
            edge.add(vsubq_s8(signDown, vld1q_s8(upBuff1 + x)), diff + x, endX - x);
            vst1q_s8(upBufft + x + 1, signDown);
        }
        std::swap(upBuff1, upBufft);
        edge.endRow();
    }
    if (!edge.store(stats, count))
        saoCuStatsE2_neon(diffStart, recStart, stride, signStart, upBufft, endX, endY, stats, count);
}

void saoCuStatsE3_neon_dotprod(const int16_t *diff, const pixel *rec, intptr_t stride, int8_t *upBuff1, int endX,
                               int endY, int32_t *stats, int32_t *count)
{
    const int16_t *const diffStart = diff;
    const pixel *const recStart = rec;
    int8_t signBuf[MAX_CU_SIZE + 17], *const signStart = signBuf + 1; // the Neon version writes to index -1
    memcpy(signStart, upBuff1, endX);

    EdgeStats edge;
    negateSigns(upBuff1, endX);
    for (int y = 0; y < endY; y++, diff += MAX_CU_SIZE, rec += stride)
    {
        for (int x = 0; x < endX; x += 16)
        {
            const int8x16_t signDown = signOf_neon(rec + x, rec + x + stride - 1);
            edge.add(vsubq_s8(signDown, vld1q_s8(upBuff1 + x)), diff + x, endX - x);
            vst1q_s8(upBuff1 + x - 1, signDown);
        }
        upBuff1[endX - 1] = x265_signOf(rec[endX] - rec[endX - 1 + stride]);
        edge.endRow();
    }
    if (!edge.store(stats, count))
        saoCuStatsE3_neon(diffStart, recStart, stride, signStart, endX, endY, stats, count);
}

}

namespace X265_NS {
void setupSaoPrimitives_neon_dotprod(EncoderPrimitives &p)
{
    p.saoCuStatsBO = saoCuStatsBO_neon_dotprod;
    p.saoCuStatsE0 = saoCuStatsE0_neon_dotprod;
    p.saoCuStatsE1 = saoCuStatsE1_neon_dotprod;
    p.saoCuStatsE2 = saoCuStatsE2_neon_dotprod;
    p.saoCuStatsE3 = saoCuStatsE3_neon_dotprod;
}
}
