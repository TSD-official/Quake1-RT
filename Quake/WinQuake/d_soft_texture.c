/* Copyright (C) 1996-1997 Id Software, Inc.
 * GPL-2.0-or-later. Texture interpolation from d_scan.c.
 * Immutable inputs allow disjoint visible spans to run on worker threads. */
#include "quakedef.h"
#include "d_local.h"
#include "d_soft.h"

void D_SoftTexture (const d_softstate_t *state, espan_t *pspan)
{
	int				count, spancount;
	unsigned char	*pbase, *pdest;
	fixed16_t		s, t, snext, tnext, sstep, tstep;
	float			sdivz, tdivz, zi, z, du, dv, spancountminus1;
	float			sdivz8stepu, tdivz8stepu, zi8stepu;

	sstep = 0;	// keep compiler happy
	tstep = 0;	// ditto

	pbase = (unsigned char *)state->cacheblock;

	sdivz8stepu = state->d_sdivzstepu * 8;
	tdivz8stepu = state->d_tdivzstepu * 8;
	zi8stepu = state->d_zistepu * 8;

	do
	{
		pdest = (unsigned char *)((byte *)state->d_viewbuffer +
				(state->screenwidth * pspan->v) + pspan->u);

		count = pspan->count;

	// calculate the initial s/z, t/z, 1/z, s, and t and clamp
		du = (float)pspan->u;
		dv = (float)pspan->v;

		sdivz = state->d_sdivzorigin + dv*state->d_sdivzstepv + du*state->d_sdivzstepu;
		tdivz = state->d_tdivzorigin + dv*state->d_tdivzstepv + du*state->d_tdivzstepu;
		zi = state->d_ziorigin + dv*state->d_zistepv + du*state->d_zistepu;
		z = (float)0x10000 / zi;	// prescale to 16.16 fixed-point

		s = (int)(sdivz * z) + state->sadjust;
		if (s > state->bbextents)
			s = state->bbextents;
		else if (s < 0)
			s = 0;

		t = (int)(tdivz * z) + state->tadjust;
		if (t > state->bbextentt)
			t = state->bbextentt;
		else if (t < 0)
			t = 0;

		do
		{
		// calculate s and t at the far end of the span
			if (count >= 8)
				spancount = 8;
			else
				spancount = count;

			count -= spancount;

			if (count)
			{
			// calculate s/z, t/z, zi->fixed s and t at far end of span,
			// calculate s and t steps across span by shifting
				sdivz += sdivz8stepu;
				tdivz += tdivz8stepu;
				zi += zi8stepu;
				z = (float)0x10000 / zi;	// prescale to 16.16 fixed-point

				snext = (int)(sdivz * z) + state->sadjust;
				if (snext > state->bbextents)
					snext = state->bbextents;
				else if (snext < 8)
					snext = 8;	// prevent round-off error on <0 steps from
								//  from causing overstepping & running off the
								//  edge of the texture

				tnext = (int)(tdivz * z) + state->tadjust;
				if (tnext > state->bbextentt)
					tnext = state->bbextentt;
				else if (tnext < 8)
					tnext = 8;	// guard against round-off error on <0 steps

				sstep = (snext - s) >> 3;
				tstep = (tnext - t) >> 3;
			}
			else
			{
			// calculate s/z, t/z, zi->fixed s and t at last pixel in span (so
			// can't step off polygon), clamp, calculate s and t steps across
			// span by division, biasing steps low so we don't run off the
			// texture
				spancountminus1 = (float)(spancount - 1);
				sdivz += state->d_sdivzstepu * spancountminus1;
				tdivz += state->d_tdivzstepu * spancountminus1;
				zi += state->d_zistepu * spancountminus1;
				z = (float)0x10000 / zi;	// prescale to 16.16 fixed-point
				snext = (int)(sdivz * z) + state->sadjust;
				if (snext > state->bbextents)
					snext = state->bbextents;
				else if (snext < 8)
					snext = 8;	// prevent round-off error on <0 steps from
								//  from causing overstepping & running off the
								//  edge of the texture

				tnext = (int)(tdivz * z) + state->tadjust;
				if (tnext > state->bbextentt)
					tnext = state->bbextentt;
				else if (tnext < 8)
					tnext = 8;	// guard against round-off error on <0 steps

				if (spancount > 1)
				{
					sstep = (snext - s) / (spancount - 1);
					tstep = (tnext - t) / (spancount - 1);
				}
			}

			do
			{
				*pdest++ = *(pbase + (s >> 16) + (t >> 16) * state->cachewidth);
				s += sstep;
				t += tstep;
			} while (--spancount > 0);

			s = snext;
			t = tnext;

		} while (count > 0);

	} while ((pspan = pspan->pnext) != NULL);
}
