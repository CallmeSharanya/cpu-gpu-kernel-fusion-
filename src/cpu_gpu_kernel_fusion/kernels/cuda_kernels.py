"""Numba CUDA kernels for grayscale blur, Sobel, histogram, and threshold."""

import math

import numpy as np
from numba import cuda, uint8


BLOCK_SIZE = 16
TILE_SIZE = BLOCK_SIZE + 2
FUSED_BLUR_SIZE = BLOCK_SIZE + 2
FUSED_INPUT_SIZE = BLOCK_SIZE + 4
BLOCK_THREAD_COUNT = BLOCK_SIZE * BLOCK_SIZE
_BLUR_WEIGHTS = ((1, 2, 1), (2, 4, 2), (1, 2, 1))
_SOBEL_X = ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))
_SOBEL_Y = ((-1, -2, -1), (0, 0, 0), (1, 2, 1))


@cuda.jit(device=True, inline=True)
def _reflect101(index, length):
    if length <= 1:
        return 0
    period = 2 * length - 2
    index = index % period
    if index >= length:
        return period - index
    return index


@cuda.jit(device=True, inline=True)
def _blur_pixel(image, y, x):
    height, width = image.shape
    total = 0
    for dy in range(-1, 2):
        source_y = _reflect101(y + dy, height)
        for dx in range(-1, 2):
            source_x = _reflect101(x + dx, width)
            total += int(image[source_y, source_x]) * _BLUR_WEIGHTS[dy + 1][dx + 1]
    return (total + 8) // 16


@cuda.jit(device=True, inline=True)
def _sobel_pixel(image, y, x):
    height, width = image.shape
    horizontal = 0
    vertical = 0
    for dy in range(-1, 2):
        source_y = _reflect101(y + dy, height)
        for dx in range(-1, 2):
            source_x = _reflect101(x + dx, width)
            value = int(image[source_y, source_x])
            horizontal += value * _SOBEL_X[dy + 1][dx + 1]
            vertical += value * _SOBEL_Y[dy + 1][dx + 1]
    magnitude = math.sqrt(horizontal * horizontal + vertical * vertical)
    if magnitude > 255:
        magnitude = 255
    return int(magnitude)


@cuda.jit
def naive_blur(image, output):
    x, y = cuda.grid(2)
    if y < image.shape[0] and x < image.shape[1]:
        output[y, x] = _blur_pixel(image, y, x)


@cuda.jit
def tiled_blur(image, output):
    tile = cuda.shared.array((TILE_SIZE, TILE_SIZE), dtype=uint8)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    x = cuda.blockIdx.x * BLOCK_SIZE + tx
    y = cuda.blockIdx.y * BLOCK_SIZE + ty
    height, width = image.shape

    source_x = _reflect101(x, width)
    source_y = _reflect101(y, height)
    tile[ty + 1, tx + 1] = image[source_y, source_x]

    if tx == 0:
        tile[ty + 1, 0] = image[source_y, _reflect101(x - 1, width)]
    if tx == BLOCK_SIZE - 1:
        tile[ty + 1, TILE_SIZE - 1] = image[
            source_y, _reflect101(x + 1, width)
        ]
    if ty == 0:
        tile[0, tx + 1] = image[_reflect101(y - 1, height), source_x]
    if ty == BLOCK_SIZE - 1:
        tile[TILE_SIZE - 1, tx + 1] = image[
            _reflect101(y + 1, height), source_x
        ]
    if tx == 0 and ty == 0:
        tile[0, 0] = image[
            _reflect101(y - 1, height), _reflect101(x - 1, width)
        ]
    if tx == BLOCK_SIZE - 1 and ty == 0:
        tile[0, TILE_SIZE - 1] = image[
            _reflect101(y - 1, height), _reflect101(x + 1, width)
        ]
    if tx == 0 and ty == BLOCK_SIZE - 1:
        tile[TILE_SIZE - 1, 0] = image[
            _reflect101(y + 1, height), _reflect101(x - 1, width)
        ]
    if tx == BLOCK_SIZE - 1 and ty == BLOCK_SIZE - 1:
        tile[TILE_SIZE - 1, TILE_SIZE - 1] = image[
            _reflect101(y + 1, height), _reflect101(x + 1, width)
        ]

    cuda.syncthreads()
    if y < height and x < width:
        total = (
            int(tile[ty, tx])
            + 2 * int(tile[ty, tx + 1])
            + int(tile[ty, tx + 2])
            + 2 * int(tile[ty + 1, tx])
            + 4 * int(tile[ty + 1, tx + 1])
            + 2 * int(tile[ty + 1, tx + 2])
            + int(tile[ty + 2, tx])
            + 2 * int(tile[ty + 2, tx + 1])
            + int(tile[ty + 2, tx + 2])
        )
        output[y, x] = (total + 8) // 16


@cuda.jit
def naive_sobel(image, output):
    x, y = cuda.grid(2)
    if y < image.shape[0] and x < image.shape[1]:
        output[y, x] = _sobel_pixel(image, y, x)


@cuda.jit
def tiled_sobel(image, output):
    tile = cuda.shared.array((TILE_SIZE, TILE_SIZE), dtype=uint8)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    x = cuda.blockIdx.x * BLOCK_SIZE + tx
    y = cuda.blockIdx.y * BLOCK_SIZE + ty
    height, width = image.shape

    source_x = _reflect101(x, width)
    source_y = _reflect101(y, height)
    tile[ty + 1, tx + 1] = image[source_y, source_x]
    if tx == 0:
        tile[ty + 1, 0] = image[source_y, _reflect101(x - 1, width)]
    if tx == BLOCK_SIZE - 1:
        tile[ty + 1, TILE_SIZE - 1] = image[
            source_y, _reflect101(x + 1, width)
        ]
    if ty == 0:
        tile[0, tx + 1] = image[_reflect101(y - 1, height), source_x]
    if ty == BLOCK_SIZE - 1:
        tile[TILE_SIZE - 1, tx + 1] = image[
            _reflect101(y + 1, height), source_x
        ]
    if tx == 0 and ty == 0:
        tile[0, 0] = image[
            _reflect101(y - 1, height), _reflect101(x - 1, width)
        ]
    if tx == BLOCK_SIZE - 1 and ty == 0:
        tile[0, TILE_SIZE - 1] = image[
            _reflect101(y - 1, height), _reflect101(x + 1, width)
        ]
    if tx == 0 and ty == BLOCK_SIZE - 1:
        tile[TILE_SIZE - 1, 0] = image[
            _reflect101(y + 1, height), _reflect101(x - 1, width)
        ]
    if tx == BLOCK_SIZE - 1 and ty == BLOCK_SIZE - 1:
        tile[TILE_SIZE - 1, TILE_SIZE - 1] = image[
            _reflect101(y + 1, height), _reflect101(x + 1, width)
        ]

    cuda.syncthreads()
    if y < height and x < width:
        horizontal = (
            -int(tile[ty, tx])
            + int(tile[ty, tx + 2])
            - 2 * int(tile[ty + 1, tx])
            + 2 * int(tile[ty + 1, tx + 2])
            - int(tile[ty + 2, tx])
            + int(tile[ty + 2, tx + 2])
        )
        vertical = (
            -int(tile[ty, tx])
            - 2 * int(tile[ty, tx + 1])
            - int(tile[ty, tx + 2])
            + int(tile[ty + 2, tx])
            + 2 * int(tile[ty + 2, tx + 1])
            + int(tile[ty + 2, tx + 2])
        )
        magnitude = math.sqrt(horizontal * horizontal + vertical * vertical)
        if magnitude > 255:
            magnitude = 255
        output[y, x] = int(magnitude)


@cuda.jit
def fused_blur_sobel(image, output):
    source_tile = cuda.shared.array(
        (FUSED_INPUT_SIZE, FUSED_INPUT_SIZE), dtype=uint8
    )
    blur_tile = cuda.shared.array((FUSED_BLUR_SIZE, FUSED_BLUR_SIZE), dtype=uint8)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    thread_id = ty * BLOCK_SIZE + tx
    block_x = cuda.blockIdx.x * BLOCK_SIZE
    block_y = cuda.blockIdx.y * BLOCK_SIZE
    height, width = image.shape

    input_elements = FUSED_INPUT_SIZE * FUSED_INPUT_SIZE
    for index in range(thread_id, input_elements, BLOCK_THREAD_COUNT):
        tile_y = index // FUSED_INPUT_SIZE
        tile_x = index % FUSED_INPUT_SIZE
        source_y = _reflect101(block_y + tile_y - 2, height)
        source_x = _reflect101(block_x + tile_x - 2, width)
        source_tile[tile_y, tile_x] = image[source_y, source_x]
    cuda.syncthreads()

    blur_elements = FUSED_BLUR_SIZE * FUSED_BLUR_SIZE
    for index in range(thread_id, blur_elements, BLOCK_THREAD_COUNT):
        tile_y = index // FUSED_BLUR_SIZE
        tile_x = index % FUSED_BLUR_SIZE
        total = (
            int(source_tile[tile_y, tile_x])
            + 2 * int(source_tile[tile_y, tile_x + 1])
            + int(source_tile[tile_y, tile_x + 2])
            + 2 * int(source_tile[tile_y + 1, tile_x])
            + 4 * int(source_tile[tile_y + 1, tile_x + 1])
            + 2 * int(source_tile[tile_y + 1, tile_x + 2])
            + int(source_tile[tile_y + 2, tile_x])
            + 2 * int(source_tile[tile_y + 2, tile_x + 1])
            + int(source_tile[tile_y + 2, tile_x + 2])
        )
        blur_tile[tile_y, tile_x] = (total + 8) // 16
    cuda.syncthreads()

    x = block_x + tx
    y = block_y + ty
    if y < height and x < width:
        horizontal = (
            -int(blur_tile[ty, tx])
            + int(blur_tile[ty, tx + 2])
            - 2 * int(blur_tile[ty + 1, tx])
            + 2 * int(blur_tile[ty + 1, tx + 2])
            - int(blur_tile[ty + 2, tx])
            + int(blur_tile[ty + 2, tx + 2])
        )
        vertical = (
            -int(blur_tile[ty, tx])
            - 2 * int(blur_tile[ty, tx + 1])
            - int(blur_tile[ty, tx + 2])
            + int(blur_tile[ty + 2, tx])
            + 2 * int(blur_tile[ty + 2, tx + 1])
            + int(blur_tile[ty + 2, tx + 2])
        )
        magnitude = math.sqrt(horizontal * horizontal + vertical * vertical)
        if magnitude > 255:
            magnitude = 255
        output[y, x] = int(magnitude)


@cuda.jit
def atomic_histogram(image, histogram):
    x, y = cuda.grid(2)
    if y < image.shape[0] and x < image.shape[1]:
        cuda.atomic.add(histogram, image[y, x], 1)


@cuda.jit
def shared_histogram(image, histogram):
    local_histogram = cuda.shared.array(256, dtype=np.int32)
    thread_id = cuda.threadIdx.y * BLOCK_SIZE + cuda.threadIdx.x
    if thread_id < 256:
        local_histogram[thread_id] = 0
    cuda.syncthreads()

    x, y = cuda.grid(2)
    if y < image.shape[0] and x < image.shape[1]:
        cuda.atomic.add(local_histogram, image[y, x], 1)
    cuda.syncthreads()

    if thread_id < 256:
        cuda.atomic.add(histogram, thread_id, local_histogram[thread_id])


@cuda.jit
def threshold_kernel(image, output, threshold_value):
    x, y = cuda.grid(2)
    if y < image.shape[0] and x < image.shape[1]:
        output[y, x] = 255 if image[y, x] > threshold_value else 0


def _input_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("Kernel input must be a NumPy array")
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Kernel input must be a non-empty 2-D uint8 image")
    if not image.flags.c_contiguous:
        raise ValueError("Kernel input must be C-contiguous")
    return image


def _launch_shape(image: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    height, width = image.shape
    threads = (BLOCK_SIZE, BLOCK_SIZE)
    blocks = (
        (width + BLOCK_SIZE - 1) // BLOCK_SIZE,
        (height + BLOCK_SIZE - 1) // BLOCK_SIZE,
    )
    return blocks, threads


def run_blur(image: np.ndarray, optimized: bool = False) -> np.ndarray:
    image = _input_image(image)
    device_image = cuda.to_device(image)
    device_output = cuda.device_array_like(device_image)
    blocks, threads = _launch_shape(image)
    (tiled_blur if optimized else naive_blur)[blocks, threads](
        device_image, device_output
    )
    return device_output.copy_to_host()


def run_sobel(image: np.ndarray, optimized: bool = False) -> np.ndarray:
    image = _input_image(image)
    device_image = cuda.to_device(image)
    device_output = cuda.device_array_like(device_image)
    blocks, threads = _launch_shape(image)
    (tiled_sobel if optimized else naive_sobel)[blocks, threads](
        device_image, device_output
    )
    return device_output.copy_to_host()


def run_fused_blur_sobel(image: np.ndarray) -> np.ndarray:
    image = _input_image(image)
    device_image = cuda.to_device(image)
    device_output = cuda.device_array_like(device_image)
    blocks, threads = _launch_shape(image)
    fused_blur_sobel[blocks, threads](device_image, device_output)
    return device_output.copy_to_host()


def run_histogram(image: np.ndarray, optimized: bool = False) -> np.ndarray:
    image = _input_image(image)
    device_image = cuda.to_device(image)
    device_histogram = cuda.to_device(np.zeros(256, dtype=np.uint32))
    blocks, threads = _launch_shape(image)
    (shared_histogram if optimized else atomic_histogram)[blocks, threads](
        device_image, device_histogram
    )
    return device_histogram.copy_to_host()


def run_threshold(image: np.ndarray, threshold_value: int) -> np.ndarray:
    image = _input_image(image)
    if not 0 <= threshold_value <= 255:
        raise ValueError("Threshold value must be between 0 and 255")
    device_image = cuda.to_device(image)
    device_output = cuda.device_array_like(device_image)
    blocks, threads = _launch_shape(image)
    threshold_kernel[blocks, threads](device_image, device_output, threshold_value)
    return device_output.copy_to_host()
