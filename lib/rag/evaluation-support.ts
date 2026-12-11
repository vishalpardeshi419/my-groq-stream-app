export class ChunkSizeCache<T> {
  private readonly entries = new Map<number, Promise<T>>();
  private reuseCount = 0;

  get cachedReuses() {
    return this.reuseCount;
  }

  async getOrCreate(chunkSize: number, create: () => Promise<T>): Promise<T> {
    const cached = this.entries.get(chunkSize);
    if (cached) {
      this.reuseCount += 1;
      return cached;
    }

    const pending = Promise.resolve().then(create);
    this.entries.set(chunkSize, pending);
    try {
      return await pending;
    } catch (error) {
      if (this.entries.get(chunkSize) === pending) {
        this.entries.delete(chunkSize);
      }
      throw error;
    }
  }
}

export function createEvaluationPacer(
  delayMs: number,
  sleep: (milliseconds: number) => Promise<void> = (milliseconds) =>
    new Promise((resolve) => setTimeout(resolve, milliseconds)),
) {
  if (!Number.isInteger(delayMs) || delayMs < 0) {
    throw new RangeError("Evaluation delay must be a non-negative integer.");
  }

  let requestCount = 0;
  return async (onWait?: (milliseconds: number) => void) => {
    if (requestCount > 0 && delayMs > 0) {
      await sleep(delayMs);
      onWait?.(delayMs);
    }
    requestCount += 1;
  };
}
