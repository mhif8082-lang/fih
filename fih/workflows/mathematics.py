from __future__ import annotations

import ast
import math
import warnings


def expression(text, variable):
    import sympy as s

    functions = {
        "sin": s.sin,
        "cos": s.cos,
        "tan": s.tan,
        "exp": s.exp,
        "log": s.log,
        "sqrt": s.sqrt,
        "abs": s.Abs,
        "asin": s.asin,
        "acos": s.acos,
        "atan": s.atan,
    }
    symbol = s.Symbol(variable, real=True)
    constants = {"pi": s.pi, "E": s.E, variable: symbol}
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Invalid expression syntax") from exc
    if len(list(ast.walk(tree))) > 100:
        raise ValueError("expression exceeds 100 syntax nodes")

    def visit(node, depth=0):
        if depth > 15:
            raise ValueError("expression nesting exceeds 15")
        if isinstance(node, ast.Expression):
            return visit(node.body, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value) or abs(node.value) > 1e100:
                raise ValueError("expression constant outside supported range")
            return s.Rational(str(node.value))
        if isinstance(node, ast.Name) and node.id in constants:
            return constants[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand, depth + 1)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                if b == 0:
                    raise ValueError("division by zero in expression")
                return a / b
            if isinstance(node.op, ast.Pow):
                if not b.is_number or not b.is_real or abs(float(b)) > 12:
                    raise ValueError("expression exponents must be real constants with magnitude <= 12")
                return a**b
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in functions
            and len(node.args) == 1
            and not node.keywords
        ):
            return functions[node.func.id](visit(node.args[0], depth + 1))
        raise ValueError(
            "Unsupported expression: only the named variable, arithmetic and approved unary functions are allowed"
        )

    return visit(tree), symbol


def calculate(config):
    import sympy as s
    import numpy as np
    from scipy.integrate import IntegrationWarning, quad

    limitations = [
        "Bounded symbolic verifier, not a general theorem prover. Variables are real; reported domain restrictions remain part of the result."
    ]
    if config["task"] == "identity":
        left, x = expression(config["left"], config["variable"])
        right, _ = expression(config["right"], config["variable"])
        residual = s.simplify(left - right)
        result = {
            "left": str(left),
            "right": str(right),
            "residual": str(residual),
            "verified": residual == 0,
            "assumptions": f"{x} is real; both expressions must be defined",
            "method": "Symbolic simplification of left minus right; zero is an identity on their common domain.",
        }
    elif config["task"] == "linear_system":
        matrix, vector = np.array(config["matrix"], dtype=float), np.array(config["vector"], dtype=float)
        condition = float(np.linalg.cond(matrix))
        if not math.isfinite(condition) or condition > 1e12:
            raise ValueError("singular or severely ill-conditioned linear system (condition > 1e12)")
        answer = np.linalg.solve(matrix, vector)
        residual = float(np.linalg.norm(matrix @ answer - vector, ord=np.inf))
        relative = residual / max(
            1.0,
            float(
                np.linalg.norm(matrix, ord=np.inf) * np.linalg.norm(answer, ord=np.inf)
                + np.linalg.norm(vector, ord=np.inf)
            ),
        )
        exact = (
            s.Matrix([[s.Rational(str(v)) for v in row] for row in config["matrix"]]).inv()
            * s.Matrix([s.Rational(str(v)) for v in config["vector"]])
            if len(vector) <= 12
            else None
        )
        result = {
            "solution": answer.tolist(),
            "exact_solution": [str(v) for v in exact] if exact is not None else None,
            "residual_infinity_norm": residual,
            "relative_backward_error": relative,
            "condition_number_2": condition,
            "verified": relative < 1e-12,
            "method": "LAPACK solve, independent substitution residual, and exact rational solution for size <= 12.",
        }
    else:
        expr, x = expression(config["expression"], config["variable"])
        primitive = s.integrate(expr, x)
        if primitive.has(s.Integral):
            raise ValueError("No closed-form antiderivative found within supported symbolic methods")
        residual = s.simplify(s.diff(primitive, x) - expr)
        result = {
            "expression": str(expr),
            "antiderivative": str(primitive),
            "derivative_residual": str(residual),
            "verified": residual == 0,
            "method": "Symbolic integration, differentiation/subtraction, and independent SciPy adaptive quadrature when bounds are supplied.",
            "assumptions": f"{x} is real on the expression domain; antiderivative includes an arbitrary constant.",
        }
        if config["bounds"]:
            a, b = config["bounds"]
            interval = s.Interval(a, b)
            domain = s.calculus.util.continuous_domain(expr, x, s.S.Reals)
            if not interval.is_subset(domain):
                raise ValueError(
                    "Definite-integral interval is not certified continuous; singular/improper integrals need separate treatment"
                )
            exact = s.simplify(primitive.subs(x, s.Rational(str(b))) - primitive.subs(x, s.Rational(str(a))))
            expected = float(exact.evalf(30))
            function = s.lambdify(x, expr, modules="math")
            with warnings.catch_warnings():
                warnings.simplefilter("error", IntegrationWarning)
                observed, error = quad(function, a, b, epsabs=1e-10, epsrel=1e-10, limit=100)
            difference = abs(observed - expected)
            tolerance = max(1e-9, abs(expected) * 1e-9, error * 10)
            result.update(
                bounds=[a, b],
                exact_definite_value=str(exact),
                numerical_value=observed,
                quadrature_error_estimate=error,
                independent_difference=difference,
                tolerance=tolerance,
                verified=result["verified"] and difference <= tolerance and math.isfinite(observed),
            )
    return {"results": result, "limitations": limitations}
