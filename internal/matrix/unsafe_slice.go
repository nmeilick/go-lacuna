package matrix

import "unsafe"

func unsafeSliceFloat32(p *float32, n int) []float32 {
	return unsafe.Slice(p, n)
}

func alignFloatSlice64(s []float32, need int) []float32 {
	if len(s) == 0 {
		return nil
	}
	off := ((64 - int(uintptr(unsafe.Pointer(&s[0]))&63)) & 63) / 4
	return s[off : off+need]
}

func alignedInt8(n int) []int8 {
	if n <= 0 {
		return nil
	}
	raw := make([]int8, n+64)
	off := (64 - int(uintptr(unsafe.Pointer(&raw[0]))&63)) & 63
	return raw[off : off+n : off+n]
}

func alignedFloat32(n int) []float32 {
	if n <= 0 {
		return nil
	}
	raw := make([]float32, n+16)
	off := ((64 - int(uintptr(unsafe.Pointer(&raw[0]))&63)) & 63) / 4
	return raw[off : off+n : off+n]
}

func packInt8Cols(in, out, colsPerTile int, w []byte) ([]int8, int) {
	padded := ((out + colsPerTile - 1) / colsPerTile) * colsPerTile
	packed := alignedInt8(in * padded)
	pos := 0
	for j := 0; j < padded; j += colsPerTile {
		for k := 0; k < in; k += 4 {
			for c := 0; c < colsPerTile; c++ {
				col := j + c
				if col < out {
					base := k*out + col
					packed[pos] = int8(w[base])
					packed[pos+1] = int8(w[base+out])
					packed[pos+2] = int8(w[base+2*out])
					packed[pos+3] = int8(w[base+3*out])
				}
				pos += 4
			}
		}
	}
	return packed, padded
}

func packFloatCols(in, out, colsPerTile int, w []float32) ([]float32, int) {
	padded := ((out + colsPerTile - 1) / colsPerTile) * colsPerTile
	packed := alignedFloat32(in * padded)
	pos := 0
	for j := 0; j < padded; j += colsPerTile {
		nCopy := min(colsPerTile, out-j)
		for k := 0; k < in; k++ {
			if nCopy > 0 {
				copy(packed[pos:pos+nCopy], w[k*out+j:k*out+j+nCopy])
			}
			pos += colsPerTile
		}
	}
	return packed, padded
}

func copyTileRows(dst *float32, dstStride int, src []float32, srcStride, rows, cols int) {
	out := unsafeSliceFloat32(dst, (rows-1)*dstStride+cols)
	for r := range rows {
		copy(out[r*dstStride:r*dstStride+cols], src[r*srcStride:r*srcStride+cols])
	}
}

func loadTileRows(dst []float32, dstStride int, src *float32, srcStride, rows, cols int) {
	in := unsafeSliceFloat32(src, (rows-1)*srcStride+cols)
	for r := range rows {
		copy(dst[r*dstStride:r*dstStride+cols], in[r*srcStride:r*srcStride+cols])
	}
}
