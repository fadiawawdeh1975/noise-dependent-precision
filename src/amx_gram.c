#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
int amx_ok(void){ return syscall(SYS_arch_prctl,0x1023,18)==0; }
typedef struct{uint8_t pal,start,r[14];uint16_t colsb[16];uint8_t rows[16];}__attribute__((packed)) cfg;
/* G = A^T A, upper blocks, inputs bf16, sums fp32 on AMX. m multiple of 32, n multiple of 32. Includes conversion and packing. */
void syrk_amx(const float*A,float*G,long m,long n){
  long nb=n/16; uint16_t*L=aligned_alloc(64,2*m*n),*Rr=aligned_alloc(64,2*m*n);
  /* L: per column block of 16: for k-chunk of 32: 16 rows (cols of A) x 32 k.  Rr: per block: k pairs x (16 cols*2) */
  #pragma omp parallel
  {
  #pragma omp for
  for(long B=0;B<nb;B++){ for(long k=0;k<m;k+=2){ __m512 a0=_mm512_loadu_ps(A+k*n+B*16),a1=_mm512_loadu_ps(A+(k+1)*n+B*16);
      __m256i h0=(__m256i)_mm512_cvtneps_pbh(a0),h1=(__m256i)_mm512_cvtneps_pbh(a1);
      __m512i z=_mm512_or_si512(_mm512_cvtepu16_epi32(h0),_mm512_slli_epi32(_mm512_cvtepu16_epi32(h1),16));
      _mm512_store_si512(Rr+(B*m+k)*16,z); uint32_t t[16]; _mm512_storeu_si512(t,z);
      long c=k/32,o=(k%32)/2; for(int i=0;i<16;i++) ((uint32_t*)(L+(B*m+c*32)*16))[i*16+o]=t[i]; } }
  cfg c; memset(&c,0,sizeof c); c.pal=1; for(int i=0;i<8;i++){c.colsb[i]=64;c.rows[i]=16;} _tile_loadconfig(&c);
  long KC=512;
  #pragma omp for schedule(dynamic,1)
  for(long I=0;I<nb;I+=2){ float T[4][256] __attribute__((aligned(64)));
    for(long J=I;J<nb;J+=2){ _tile_zero(0);_tile_zero(1);_tile_zero(2);_tile_zero(3);
      for(long k=0;k<m;k+=32){ _tile_loadd(4,L+(I*m+k)*16,64); _tile_loadd(5,L+((I+1)*m+k)*16,64); _tile_loadd(6,Rr+(J*m+k)*16,64); _tile_loadd(7,Rr+((J+1)*m+k)*16,64);
        _tile_dpbf16ps(0,4,6);_tile_dpbf16ps(1,4,7);_tile_dpbf16ps(2,5,6);_tile_dpbf16ps(3,5,7); }
      _tile_stored(0,T[0],64);_tile_stored(1,T[1],64);_tile_stored(2,T[2],64);_tile_stored(3,T[3],64);
      for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int i=0;i<16;i++) memcpy(G+((I+a)*16+i)*n+(J+b)*16,T[a*2+b]+i*16,64); } }
  _tile_release(); }
  free(L);free(Rr); }
