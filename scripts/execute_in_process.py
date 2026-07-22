"""Validation runner for environments that cannot start a Jupyter kernel."""

import ast
import contextlib
import io
import os
import traceback
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "stock_price_prediction.ipynb"


def execute_source(source: str, namespace: dict) -> object:
    """Execute a cell and return its final expression, if it has one."""
    tree = ast.parse(source, filename=str(NOTEBOOK), mode="exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        expression = ast.Expression(tree.body.pop().value)
        if tree.body:
            exec(compile(tree, str(NOTEBOOK), "exec"), namespace)
        return eval(compile(expression, str(NOTEBOOK), "eval"), namespace)
    exec(compile(tree, str(NOTEBOOK), "exec"), namespace)
    return None


def main() -> None:
    os.chdir(ROOT)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    namespace = {"__name__": "__main__"}
    execution_count = 0

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue

        execution_count += 1
        output_buffer = io.StringIO()
        cell.outputs = []
        cell.execution_count = execution_count

        try:
            with contextlib.redirect_stdout(output_buffer), contextlib.redirect_stderr(
                output_buffer
            ):
                final_value = execute_source(cell.source, namespace)
                if final_value is not None:
                    print(final_value)
        except Exception as exc:
            captured = output_buffer.getvalue()
            if captured:
                cell.outputs.append(
                    nbformat.v4.new_output("stream", name="stdout", text=captured)
                )
            cell.outputs.append(
                nbformat.v4.new_output(
                    "error",
                    ename=type(exc).__name__,
                    evalue=str(exc),
                    traceback=traceback.format_exc().splitlines(),
                )
            )
            nbformat.write(notebook, NOTEBOOK)
            raise

        captured = output_buffer.getvalue()
        if captured:
            cell.outputs.append(
                nbformat.v4.new_output("stream", name="stdout", text=captured)
            )

    nbformat.write(notebook, NOTEBOOK)
    print(f"Validated {execution_count} code cells and saved outputs: {NOTEBOOK}")


if __name__ == "__main__":
    main()

