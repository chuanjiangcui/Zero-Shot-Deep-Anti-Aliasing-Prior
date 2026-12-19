import numpy as np

def calc_crop(large_size, small_size):
    """large_size 안의 중앙에 small_size를 배치할 slice 튜플 생성"""
    return tuple(
        slice((L // 2) - (s // 2), (L // 2) + ((s + 1) // 2))
        for L, s in zip(large_size, small_size)
    )

def fftc_np(x):
    """Centered FFT (JAX 스케일과 동일: 1/N)"""
    axes = tuple(range(x.ndim))
    n = np.prod(x.shape)
    x = np.fft.ifftshift(x, axes=axes)
    x = np.fft.fftn(x, axes=axes) / n
    x = np.fft.fftshift(x, axes=axes)
    return x

def ifftc_np(x):
    """Centered IFFT (JAX 스케일과 동일: *N)"""
    axes = tuple(range(x.ndim))
    n = np.prod(x.shape)
    x = np.fft.ifftshift(x, axes=axes)
    x = np.fft.ifftn(x, axes=axes) * n
    x = np.fft.fftshift(x, axes=axes)
    return x

def consist_data_np(x, out):
    """
    out의 k-space 중심을 x의 k-space로 덮어쓰기 (실수/복소 일치 필요)
    x.shape <= out.shape (각 축별)
    """
    assert x.ndim == out.ndim, "x와 out의 차원 수가 같아야 합니다."
    assert all(si <= so for si, so in zip(x.shape, out.shape)), "각 축에서 x가 out보다 작거나 같아야 합니다."
    assert np.iscomplexobj(x) == np.iscomplexobj(out), "실수/복소 타입이 일치해야 합니다."

    X = fftc_np(x)
    O = fftc_np(out)
    crop = calc_crop(out.shape, x.shape)
    O[crop] = X
    y = ifftc_np(O)
    if not np.iscomplexobj(x):
        y = y.real
    return y


def fill_zero(x, out_size):
    """
    NumPy 버전: jnp.zeros_like(x, shape=out_size) 대응
    x와 같은 dtype으로 out_size 크기의 0배열을 만들고 consist_data 적용
    """
    out = np.zeros(out_size, dtype=x.dtype)
    return consist_data_np(x, out)

