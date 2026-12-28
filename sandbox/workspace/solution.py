# <conditioned_pattern_placeholder>
def count_http_classes(codes: list[int]) -> dict[str, int]:
    counts = {'2xx': 0, '3xx': 0, '4xx': 0, '5xx': 0}
    for code in codes:
        bucket = f'{code // 100}xx'
        if bucket in counts:
            counts[bucket] += 1
    return counts
