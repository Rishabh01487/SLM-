export abstract class BaseClassifier {
  protected _classes: number[] | null = null;
  public nClasses = 0;

  get classes(): number[] | null {
    return this._classes;
  }

  abstract partialFit(X: number[][], y: number[], classes?: number[]): this;
  abstract predict(X: number[][]): number[];
  abstract predictProba(X: number[][]): number[][];

  reset(): void {
    this._classes = null;
    this.nClasses = 0;
  }
}
