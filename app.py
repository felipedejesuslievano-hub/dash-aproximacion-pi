import math
import numpy as np
from math import gcd
import os

from dash import Dash, dcc, html, Input, Output, State, callback_context, no_update
import plotly.graph_objects as go
import dash_bootstrap_components as dbc


# ============================================================
# Utilidades generales
# ============================================================

PI_REAL = math.pi
rng = np.random.default_rng()


def empty_figure(title=""):
    fig = go.Figure()
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin=dict(l=30, r=30, t=50, b=30),
        height=520,
    )
    return fig


# ============================================================
# 1) Monedas por secuencias
# ============================================================


def simulate_coin_sequences(n):
    tosses = rng.binomial(1, 0.5, n)

    segments = []
    current = []
    heads = 0
    tails = 0
    ratios = []

    for toss in tosses:
        current.append(int(toss))
        if toss == 1:
            heads += 1
        else:
            tails += 1

        if heads > tails:
            ratio = heads / len(current)
            ratios.append(ratio)
            segments.append(
                {
                    "seq": current.copy(),
                    "heads": heads,
                    "tails": tails,
                    "length": len(current),
                    "ratio": ratio,
                }
            )
            current = []
            heads = 0
            tails = 0

    pi_est = 4 * np.mean(ratios) if len(ratios) > 0 else np.nan

    return {
        "tosses": tosses.tolist(),
        "segments": segments,
        "pi_est": pi_est,
        "num_segments": len(segments),
    }


def figure_coin_sequences(data, upto):
    segments = data["segments"]
    upto = min(upto, len(segments))

    fig = go.Figure()

    x = list(range(1, upto + 1))
    y = [segments[i]["ratio"] for i in range(upto)]

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            name="Ratio de la secuencia",
            hovertemplate="Secuencia %{x}<br>Ratio=%{y:.4f}<extra></extra>",
        )
    )

    if upto > 0:
        cum_pi = [4 * np.mean(y[:i]) for i in range(1, len(y) + 1)]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=cum_pi,
                mode="lines",
                name="Aproximación de π",
                yaxis="y2",
                hovertemplate="Secuencia %{x}<br>π≈%{y:.5f}<extra></extra>",
            )
        )

    fig.add_hline(y=PI_REAL / 4, line_dash="dash", annotation_text="π/4")

    fig.update_layout(
        title="Método de secuencias de monedas",
        template="plotly_white",
        height=520,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis_title="Número de secuencia cerrada",
        yaxis=dict(title="Ratio heads / longitud"),
        yaxis2=dict(
            title="Aproximación de π",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def coin_sequence_cards(data, upto):
    segments = data["segments"][: min(upto, len(data["segments"]))]
    cards = []

    if not segments:
        return html.Div("Aún no hay secuencias cerradas para mostrar.")

    for i, seg in enumerate(segments[-6:], start=max(1, len(segments) - 5)):
        seq_text = " ".join("C" if x == 1 else "S" for x in seg["seq"])
        cards.append(
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H6(f"Secuencia {i}", className="card-title"),
                        html.Div(f"Lanzamientos: {seq_text}", style={"fontFamily": "monospace"}),
                        html.Div(
                            f"Caras={seg['heads']} | Sellos={seg['tails']} | Longitud={seg['length']} | Ratio={seg['ratio']:.4f}"
                        ),
                    ]
                ),
                className="mb-2 shadow-sm",
            )
        )
    return cards


# ============================================================
# 2) Puntos en círculo inscrito
# ============================================================


def simulate_circle_points(n):
    x = rng.uniform(-1, 1, n)
    y = rng.uniform(-1, 1, n)
    inside = x**2 + y**2 <= 1
    cumulative = 4 * np.cumsum(inside) / np.arange(1, n + 1)
    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "inside": inside.tolist(),
        "cum_pi": cumulative.tolist(),
        "pi_est": float(cumulative[-1]),
    }


def figure_circle_points(data, upto):
    upto = min(upto, len(data["x"]))
    x = np.array(data["x"][:upto])
    y = np.array(data["y"][:upto])
    inside = np.array(data["inside"][:upto], dtype=bool)

    theta = np.linspace(0, 2 * np.pi, 400)
    circle_x = np.cos(theta)
    circle_y = np.sin(theta)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=circle_x, y=circle_y, mode="lines", name="Círculo"))

    if np.any(inside):
        fig.add_trace(
            go.Scatter(
                x=x[inside],
                y=y[inside],
                mode="markers",
                name="Dentro",
                marker=dict(size=6),
            )
        )
    if np.any(~inside):
        fig.add_trace(
            go.Scatter(
                x=x[~inside],
                y=y[~inside],
                mode="markers",
                name="Fuera",
                marker=dict(size=6),
            )
        )

    fig.update_layout(
        title="Puntos en un círculo inscrito en el cuadrado",
        template="plotly_white",
        height=520,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis=dict(range=[-1.05, 1.05], scaleanchor="y", title="x"),
        yaxis=dict(range=[-1.05, 1.05], title="y"),
    )
    fig.add_shape(type="rect", x0=-1, x1=1, y0=-1, y1=1, line=dict(width=1))
    return fig


def figure_circle_convergence(data, upto):
    upto = min(upto, len(data["cum_pi"]))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(1, upto + 1)),
            y=data["cum_pi"][:upto],
            mode="lines",
            name="π estimado",
        )
    )
    fig.add_hline(y=PI_REAL, line_dash="dash", annotation_text="π real")
    fig.update_layout(
        title="Convergencia de la estimación",
        template="plotly_white",
        height=320,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis_title="Número de puntos",
        yaxis_title="Estimación de π",
    )
    return fig


# ============================================================
# 3) Agujas de Buffon
# ============================================================


def simulate_buffon(n, L, m):
    t = L / (m + 1)
    a = float(rng.uniform(0.2 * t, 0.9 * t))

    centers_x = rng.uniform(-L / 2, L / 2, n)
    centers_y = rng.uniform(-L / 2, L / 2, n)
    theta = rng.uniform(-np.pi / 2, np.pi / 2, n)

    y1 = centers_y - (a / 2) * np.sin(theta)
    y2 = centers_y + (a / 2) * np.sin(theta)

    u = centers_y + L / 2
    r = np.mod(u, t)
    delta = np.minimum(r, t - r)
    crosses = delta <= (a / 2) * np.abs(np.sin(theta))

    crossing_counts = np.cumsum(crosses)
    idx = np.arange(1, n + 1)
    pi_seq = np.full(n, np.nan)
    valid = crossing_counts > 0
    pi_seq[valid] = (2 * a * idx[valid]) / (t * crossing_counts[valid])

    return {
        "L": L,
        "m": m,
        "t": float(t),
        "a": float(a),
        "x": centers_x.tolist(),
        "y": centers_y.tolist(),
        "theta": theta.tolist(),
        "y1": y1.tolist(),
        "y2": y2.tolist(),
        "crosses": crosses.tolist(),
        "pi_seq": pi_seq.tolist(),
        "pi_est": float(pi_seq[valid][-1]) if np.any(valid) else np.nan,
    }


def figure_buffon_needles(data, upto):
    upto = min(upto, len(data["x"]))
    L = data["L"]
    t = data["t"]

    fig = go.Figure()

    line_positions = [-L / 2 + (i + 1) * t for i in range(data["m"])]
    for yp in line_positions:
        fig.add_hline(y=yp, line_dash="dot")

    for i in range(upto):
        x0 = data["x"][i] - (data["a"] / 2) * math.cos(data["theta"][i])
        x1 = data["x"][i] + (data["a"] / 2) * math.cos(data["theta"][i])
        y0 = data["y1"][i]
        y1 = data["y2"][i]
        width = 3 if data["crosses"][i] else 1.5
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=width),
                name="Cruza" if data["crosses"][i] else "No cruza",
                showlegend=False,
                hovertemplate=(
                    f"Aguja {i + 1}<br>Cruza línea: {'Sí' if data['crosses'][i] else 'No'}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Simulación visual de agujas de Buffon",
        template="plotly_white",
        height=520,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis=dict(range=[-L / 2, L / 2], title="x"),
        yaxis=dict(range=[-L / 2, L / 2], scaleanchor="x", title="y"),
    )
    return fig


def figure_buffon_convergence(data, upto):
    upto = min(upto, len(data["pi_seq"]))
    y = np.array(data["pi_seq"][:upto], dtype=float)
    x = np.arange(1, upto + 1)

    fig = go.Figure()
    valid = ~np.isnan(y)
    fig.add_trace(go.Scatter(x=x[valid], y=y[valid], mode="lines", name="π estimado"))
    fig.add_hline(y=PI_REAL, line_dash="dash", annotation_text="π real")
    fig.update_layout(
        title="Convergencia de Buffon",
        template="plotly_white",
        height=320,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis_title="Número de agujas",
        yaxis_title="Estimación de π",
    )
    return fig


# ============================================================
# 4) Coprimos
# ============================================================


def simulate_coprimes(n, max_int=100):
    a = rng.integers(1, max_int + 1, n)
    b = rng.integers(1, max_int + 1, n)
    cop = np.array([gcd(int(x), int(y)) == 1 for x, y in zip(a, b)])
    cum_prop = np.cumsum(cop) / np.arange(1, n + 1)
    cum_pi = np.sqrt(6 / cum_prop)
    return {
        "a": a.tolist(),
        "b": b.tolist(),
        "cop": cop.tolist(),
        "cum_pi": cum_pi.tolist(),
        "pi_est": float(cum_pi[-1]),
        "max_int": max_int,
    }


def figure_coprimes_grid(data, upto):
    upto = min(upto, len(data["a"]))
    a = np.array(data["a"][:upto])
    b = np.array(data["b"][:upto])
    cop = np.array(data["cop"][:upto], dtype=bool)

    fig = go.Figure()
    if np.any(cop):
        fig.add_trace(
            go.Scatter(
                x=a[cop],
                y=b[cop],
                mode="markers",
                name="Coprimos",
                marker=dict(size=8),
            )
        )
    if np.any(~cop):
        fig.add_trace(
            go.Scatter(
                x=a[~cop],
                y=b[~cop],
                mode="markers",
                name="No coprimos",
                marker=dict(size=8),
            )
        )
    fig.update_layout(
        title="Pares aleatorios de enteros",
        template="plotly_white",
        height=520,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis_title="a",
        yaxis_title="b",
    )
    return fig


def figure_coprimes_convergence(data, upto):
    upto = min(upto, len(data["cum_pi"]))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(1, upto + 1)),
            y=data["cum_pi"][:upto],
            mode="lines",
            name="π estimado",
        )
    )
    fig.add_hline(y=PI_REAL, line_dash="dash", annotation_text="π real")
    fig.update_layout(
        title="Convergencia usando coprimos",
        template="plotly_white",
        height=320,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis_title="Número de pares",
        yaxis_title="Estimación de π",
    )
    return fig


# ============================================================
# 5) Integral bajo la curva 1/(1+x^2)
# ============================================================


def simulate_integral(n):
    x = rng.uniform(-1, 1, n)
    y = rng.uniform(0, 1, n)
    f = 1 / (1 + x**2)
    under = y <= f
    cum_pi = 4 * np.cumsum(under) / np.arange(1, n + 1)
    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "f": f.tolist(),
        "under": under.tolist(),
        "cum_pi": cum_pi.tolist(),
        "pi_est": float(cum_pi[-1]),
    }


def figure_integral(data, upto):
    upto = min(upto, len(data["x"]))
    x = np.array(data["x"][:upto])
    y = np.array(data["y"][:upto])
    under = np.array(data["under"][:upto], dtype=bool)

    grid = np.linspace(-1, 1, 400)
    curve = 1 / (1 + grid**2)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=curve, mode="lines", name="1/(1+x²)"))
    if np.any(under):
        fig.add_trace(
            go.Scatter(
                x=x[under],
                y=y[under],
                mode="markers",
                name="Debajo",
                marker=dict(size=6),
            )
        )
    if np.any(~under):
        fig.add_trace(
            go.Scatter(
                x=x[~under],
                y=y[~under],
                mode="markers",
                name="Encima",
                marker=dict(size=6),
            )
        )
    fig.update_layout(
        title="Monte Carlo bajo la curva y = 1 / (1+x²)",
        template="plotly_white",
        height=520,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis=dict(range=[-1.05, 1.05], title="x"),
        yaxis=dict(range=[-0.02, 1.05], title="y"),
    )
    return fig


def figure_integral_convergence(data, upto):
    upto = min(upto, len(data["cum_pi"]))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(1, upto + 1)),
            y=data["cum_pi"][:upto],
            mode="lines",
            name="π estimado",
        )
    )
    fig.add_hline(y=PI_REAL, line_dash="dash", annotation_text="π real")
    fig.update_layout(
        title="Convergencia por integración Monte Carlo",
        template="plotly_white",
        height=320,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis_title="Número de puntos",
        yaxis_title="Estimación de π",
    )
    return fig


# ============================================================
# 6) Random walk
# ============================================================


def simulate_random_walk(n_walks, m):
    # Se simulan caminatas de 2m pasos.
    # Regreso exacto al origen tras 2m pasos: P(S_2m=(0,0)) ~ 1/(pi*m)
    # por tanto π ~ 1 / (m p_m)
    returns = []
    paths = []

    for _ in range(n_walks):
        x = [0]
        y = [0]
        cx, cy = 0, 0
        for _ in range(2 * m):
            step = rng.integers(0, 4)
            if step == 0:
                cx += 1
            elif step == 1:
                cy += 1
            elif step == 2:
                cx -= 1
            else:
                cy -= 1
            x.append(cx)
            y.append(cy)
        ret = int(cx == 0 and cy == 0)
        returns.append(ret)
        paths.append((x, y))

    returns = np.array(returns)
    cum_p = np.cumsum(returns) / np.arange(1, n_walks + 1)
    cum_pi = np.full(n_walks, np.nan)
    valid = cum_p > 0
    cum_pi[valid] = 1 / (m * cum_p[valid])

    return {
        "m": m,
        "returns": returns.tolist(),
        "paths": paths,
        "cum_pi": cum_pi.tolist(),
        "pi_est": float(cum_pi[valid][-1]) if np.any(valid) else np.nan,
    }


def figure_random_walk_paths(data, upto):
    upto = min(upto, len(data["paths"]))
    fig = go.Figure()

    for i in range(upto):
        x, y = data["paths"][i]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                marker=dict(size=4),
                name=f"Walk {i+1}",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(x=[0], y=[0], mode="markers", name="Origen", marker=dict(size=10, symbol="x"))
    )

    fig.update_layout(
        title="Caminatas aleatorias en 2D",
        template="plotly_white",
        height=520,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis_title="x",
        yaxis_title="y",
        xaxis=dict(scaleanchor="y"),
    )
    return fig


def figure_random_walk_convergence(data, upto):
    upto = min(upto, len(data["cum_pi"]))
    y = np.array(data["cum_pi"][:upto], dtype=float)
    x = np.arange(1, upto + 1)

    fig = go.Figure()
    valid = ~np.isnan(y)
    fig.add_trace(go.Scatter(x=x[valid], y=y[valid], mode="lines", name="π estimado"))
    fig.add_hline(y=PI_REAL, line_dash="dash", annotation_text="π real")
    fig.update_layout(
        title="Convergencia con random walk",
        template="plotly_white",
        height=320,
        margin=dict(l=30, r=30, t=50, b=30),
        xaxis_title="Número de caminatas",
        yaxis_title="Estimación de π",
    )
    return fig


# ============================================================
# App
# ============================================================

app = Dash(__name__, external_stylesheets=[dbc.themes.MINTY])
app.title = "Visualización de métodos para aproximar π"
server = app.server


def method_controls(prefix, n_default=300, n_max=2000, extra=None):
    children = [
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.Label("Número de simulaciones / puntos"),
                        dcc.Slider(
                            id=f"{prefix}-n",
                            min=20,
                            max=n_max,
                            step=10,
                            value=n_default,
                            marks={20: "20", n_max // 2: str(n_max // 2), n_max: str(n_max)},
                            tooltip={"placement": "bottom", "always_visible": False},
                        ),
                    ],
                    md=8,
                ),
                dbc.Col(
                    [
                        html.Label("Velocidad de animación"),
                        dcc.Slider(
                            id=f"{prefix}-speed",
                            min=100,
                            max=1200,
                            step=100,
                            value=400,
                            marks={100: "rápida", 600: "media", 1200: "lenta"},
                            tooltip={"placement": "bottom", "always_visible": False},
                        ),
                    ],
                    md=4,
                ),
            ],
            className="mb-3",
        ),
        dbc.ButtonGroup(
            [
                dbc.Button("Simular", id=f"{prefix}-simulate", color="primary"),
                dbc.Button("Play", id=f"{prefix}-play", color="success"),
                dbc.Button("Pause", id=f"{prefix}-pause", color="warning"),
                dbc.Button("Reiniciar vista", id=f"{prefix}-reset", color="secondary"),
            ],
            className="mb-3",
        ),
    ]
    if extra:
        children.extend(extra)
    return children


app.layout = dbc.Container(
    [
        html.H1("Aproximación visual de π", className="mt-4 mb-2"),
        html.P(
            "Cada pestaña muestra un método distinto y permite ver cómo se construye la aproximación paso a paso.",
            className="text-muted",
        ),
        dbc.Alert(
            "Nota: el método de random walk aquí usa el retorno exacto al origen después de 2m pasos, porque ahí sí aparece la aproximación asintótica π ≈ 1/(m p_m).",
            color="info",
            className="mb-4",
        ),
        dcc.Tabs(
            id="tabs-pi",
            value="tab-circle",
            children=[
                dcc.Tab(
                    label="Círculo inscrito",
                    value="tab-circle",
                    children=[
                        dbc.Card(
                            dbc.CardBody(
                                method_controls("circle", n_default=400, n_max=3000)
                                + [
                                    dcc.Store(id="circle-store"),
                                    dcc.Store(id="circle-step", data=0),
                                    dcc.Interval(id="circle-interval", interval=400, disabled=True),
                                    dbc.Row(
                                        [
                                            dbc.Col(dcc.Graph(id="circle-graph"), md=8),
                                            dbc.Col(dcc.Graph(id="circle-convergence"), md=4),
                                        ]
                                    ),
                                    html.Div(id="circle-text", className="mt-2"),
                                ]
                            ),
                            className="shadow-sm mt-3",
                        )
                    ],
                ),
                dcc.Tab(
                    label="Buffon",
                    value="tab-buffon",
                    children=[
                        dbc.Card(
                            dbc.CardBody(
                                method_controls(
                                    "buffon",
                                    n_default=150,
                                    n_max=800,
                                    extra=[
                                        dbc.Row(
                                            [
                                                dbc.Col(
                                                    [
                                                        html.Label("Lado del cuadrado L"),
                                                        dcc.Input(id="buffon-L", type="number", value=1, step=0.1),
                                                    ],
                                                    md=4,
                                                ),
                                                dbc.Col(
                                                    [
                                                        html.Label("Número de líneas internas m"),
                                                        dcc.Input(id="buffon-m", type="number", value=4, step=1, min=1),
                                                    ],
                                                    md=4,
                                                ),
                                            ],
                                            className="mb-3",
                                        )
                                    ],
                                )
                                + [
                                    dcc.Store(id="buffon-store"),
                                    dcc.Store(id="buffon-step", data=0),
                                    dcc.Interval(id="buffon-interval", interval=400, disabled=True),
                                    dbc.Row(
                                        [
                                            dbc.Col(dcc.Graph(id="buffon-graph"), md=8),
                                            dbc.Col(dcc.Graph(id="buffon-convergence"), md=4),
                                        ]
                                    ),
                                    html.Div(id="buffon-text", className="mt-2"),
                                ]
                            ),
                            className="shadow-sm mt-3",
                        )
                    ],
                ),
                dcc.Tab(
                    label="Integral Monte Carlo",
                    value="tab-integral",
                    children=[
                        dbc.Card(
                            dbc.CardBody(
                                method_controls("integral", n_default=400, n_max=3000)
                                + [
                                    dcc.Store(id="integral-store"),
                                    dcc.Store(id="integral-step", data=0),
                                    dcc.Interval(id="integral-interval", interval=400, disabled=True),
                                    dbc.Row(
                                        [
                                            dbc.Col(dcc.Graph(id="integral-graph"), md=8),
                                            dbc.Col(dcc.Graph(id="integral-convergence"), md=4),
                                        ]
                                    ),
                                    html.Div(id="integral-text", className="mt-2"),
                                ]
                            ),
                            className="shadow-sm mt-3",
                        )
                    ],
                ),
                dcc.Tab(
                    label="Coprimos",
                    value="tab-coprime",
                    children=[
                        dbc.Card(
                            dbc.CardBody(
                                method_controls(
                                    "coprime",
                                    n_default=300,
                                    n_max=2000,
                                    extra=[
                                        dbc.Row(
                                            [
                                                dbc.Col(
                                                    [
                                                        html.Label("Máximo entero a muestrear"),
                                                        dcc.Slider(
                                                            id="coprime-maxint",
                                                            min=20,
                                                            max=500,
                                                            step=10,
                                                            value=100,
                                                            marks={20: "20", 250: "250", 500: "500"},
                                                            tooltip={"placement": "bottom", "always_visible": False},
                                                        ),
                                                    ]
                                                )
                                            ],
                                            className="mb-3",
                                        )
                                    ],
                                )
                                + [
                                    dcc.Store(id="coprime-store"),
                                    dcc.Store(id="coprime-step", data=0),
                                    dcc.Interval(id="coprime-interval", interval=400, disabled=True),
                                    dbc.Row(
                                        [
                                            dbc.Col(dcc.Graph(id="coprime-graph"), md=8),
                                            dbc.Col(dcc.Graph(id="coprime-convergence"), md=4),
                                        ]
                                    ),
                                    html.Div(id="coprime-text", className="mt-2"),
                                ]
                            ),
                            className="shadow-sm mt-3",
                        )
                    ],
                ),
                dcc.Tab(
                    label="Monedas",
                    value="tab-coins",
                    children=[
                        dbc.Card(
                            dbc.CardBody(
                                method_controls("coins", n_default=500, n_max=4000)
                                + [
                                    dcc.Store(id="coins-store"),
                                    dcc.Store(id="coins-step", data=0),
                                    dcc.Interval(id="coins-interval", interval=400, disabled=True),
                                    dbc.Row(
                                        [
                                            dbc.Col(dcc.Graph(id="coins-graph"), md=8),
                                            dbc.Col(html.Div(id="coins-cards"), md=4),
                                        ]
                                    ),
                                    html.Div(id="coins-text", className="mt-2"),
                                ]
                            ),
                            className="shadow-sm mt-3",
                        )
                    ],
                ),
                dcc.Tab(
                    label="Random walk",
                    value="tab-rw",
                    children=[
                        dbc.Card(
                            dbc.CardBody(
                                method_controls(
                                    "rw",
                                    n_default=80,
                                    n_max=400,
                                    extra=[
                                        dbc.Row(
                                            [
                                                dbc.Col(
                                                    [
                                                        html.Label("m (cada caminata tiene 2m pasos)"),
                                                        dcc.Slider(
                                                        id="rw-m",
                                                        min=2,
                                                        max=80,
                                                        step=1,
                                                        value=15,
                                                        marks={2: "2", 40: "40", 80: "80"},
                                                        tooltip={"placement": "bottom", "always_visible": False},
                                                    ),
                                                    ]
                                                )
                                            ],
                                            className="mb-3",
                                        )
                                    ],
                                )
                                + [
                                    dcc.Store(id="rw-store"),
                                    dcc.Store(id="rw-step", data=0),
                                    dcc.Interval(id="rw-interval", interval=400, disabled=True),
                                    dbc.Row(
                                        [
                                            dbc.Col(dcc.Graph(id="rw-graph"), md=8),
                                            dbc.Col(dcc.Graph(id="rw-convergence"), md=4),
                                        ]
                                    ),
                                    html.Div(id="rw-text", className="mt-2"),
                                ]
                            ),
                            className="shadow-sm mt-3",
                        )
                    ],
                ),
            ],
        ),
    ],
    fluid=True,
    className="pb-4",
)


# ============================================================
# Callbacks genéricos auxiliares
# ============================================================


def interval_state(triggered_id, current_disabled):
    if triggered_id and triggered_id.endswith("-play"):
        return False
    if triggered_id and triggered_id.endswith("-pause"):
        return True
    return current_disabled


# ============================================================
# Circle callbacks
# ============================================================


@app.callback(
    Output("circle-store", "data"),
    Output("circle-step", "data"),
    Input("circle-simulate", "n_clicks"),
    State("circle-n", "value"),
    prevent_initial_call=True,
)
def circle_simulate(_, n):
    data = simulate_circle_points(n)
    return data, 0


@app.callback(
    Output("circle-interval", "disabled"),
    Output("circle-interval", "interval"),
    Input("circle-play", "n_clicks"),
    Input("circle-pause", "n_clicks"),
    Input("circle-speed", "value"),
    State("circle-interval", "disabled"),
)
def circle_control(_, __, speed, disabled):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else None
    return interval_state(trig, disabled), speed


@app.callback(
    Output("circle-step", "data", allow_duplicate=True),
    Input("circle-interval", "n_intervals"),
    Input("circle-reset", "n_clicks"),
    State("circle-step", "data"),
    State("circle-store", "data"),
    prevent_initial_call=True,
)
def circle_stepper(_, reset_clicks, step, data):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0]
    if trig == "circle-reset":
        return 0
    if not data:
        return step
    return min(step + 10, len(data["x"]))


@app.callback(
    Output("circle-graph", "figure"),
    Output("circle-convergence", "figure"),
    Output("circle-text", "children"),
    Input("circle-store", "data"),
    Input("circle-step", "data"),
)
def circle_render(data, step):
    if not data:
        return empty_figure("Círculo inscrito"), empty_figure("Convergencia"), "Pulsa Simular para comenzar."
    pi_est = data["cum_pi"][max(step - 1, 0)] if step > 0 else np.nan
    txt = f"Puntos mostrados: {step} | π estimado: {pi_est:.6f}" if step > 0 else "Puntos mostrados: 0"
    return figure_circle_points(data, step), figure_circle_convergence(data, step), txt


# ============================================================
# Buffon callbacks
# ============================================================


@app.callback(
    Output("buffon-store", "data"),
    Output("buffon-step", "data"),
    Input("buffon-simulate", "n_clicks"),
    State("buffon-n", "value"),
    State("buffon-L", "value"),
    State("buffon-m", "value"),
    prevent_initial_call=True,
)
def buffon_simulate(_, n, L, m):
    data = simulate_buffon(int(n), float(L), int(m))
    return data, 0


@app.callback(
    Output("buffon-interval", "disabled"),
    Output("buffon-interval", "interval"),
    Input("buffon-play", "n_clicks"),
    Input("buffon-pause", "n_clicks"),
    Input("buffon-speed", "value"),
    State("buffon-interval", "disabled"),
)
def buffon_control(_, __, speed, disabled):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else None
    return interval_state(trig, disabled), speed


@app.callback(
    Output("buffon-step", "data", allow_duplicate=True),
    Input("buffon-interval", "n_intervals"),
    Input("buffon-reset", "n_clicks"),
    State("buffon-step", "data"),
    State("buffon-store", "data"),
    prevent_initial_call=True,
)
def buffon_stepper(_, __, step, data):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0]
    if trig == "buffon-reset":
        return 0
    if not data:
        return step
    return min(step + 1, len(data["x"]))


@app.callback(
    Output("buffon-graph", "figure"),
    Output("buffon-convergence", "figure"),
    Output("buffon-text", "children"),
    Input("buffon-store", "data"),
    Input("buffon-step", "data"),
)
def buffon_render(data, step):
    if not data:
        return empty_figure("Buffon"), empty_figure("Convergencia"), "Pulsa Simular para comenzar."
    crosses = sum(data["crosses"][:step]) if step > 0 else 0
    valid_vals = [v for v in data["pi_seq"][:step] if not (v is None or (isinstance(v, float) and np.isnan(v)))]
    pi_est = valid_vals[-1] if valid_vals else float("nan")
    txt = (
        f"Agujas mostradas: {step} | Cruces: {crosses} | longitud a={data['a']:.4f} | separación t={data['t']:.4f}"
        + (f" | π estimado: {pi_est:.6f}" if valid_vals else " | π estimado: aún no disponible")
    )
    return figure_buffon_needles(data, step), figure_buffon_convergence(data, step), txt


# ============================================================
# Integral callbacks
# ============================================================


@app.callback(
    Output("integral-store", "data"),
    Output("integral-step", "data"),
    Input("integral-simulate", "n_clicks"),
    State("integral-n", "value"),
    prevent_initial_call=True,
)
def integral_simulate(_, n):
    data = simulate_integral(n)
    return data, 0


@app.callback(
    Output("integral-interval", "disabled"),
    Output("integral-interval", "interval"),
    Input("integral-play", "n_clicks"),
    Input("integral-pause", "n_clicks"),
    Input("integral-speed", "value"),
    State("integral-interval", "disabled"),
)
def integral_control(_, __, speed, disabled):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else None
    return interval_state(trig, disabled), speed


@app.callback(
    Output("integral-step", "data", allow_duplicate=True),
    Input("integral-interval", "n_intervals"),
    Input("integral-reset", "n_clicks"),
    State("integral-step", "data"),
    State("integral-store", "data"),
    prevent_initial_call=True,
)
def integral_stepper(_, __, step, data):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0]
    if trig == "integral-reset":
        return 0
    if not data:
        return step
    return min(step + 10, len(data["x"]))


@app.callback(
    Output("integral-graph", "figure"),
    Output("integral-convergence", "figure"),
    Output("integral-text", "children"),
    Input("integral-store", "data"),
    Input("integral-step", "data"),
)
def integral_render(data, step):
    if not data:
        return empty_figure("Integral"), empty_figure("Convergencia"), "Pulsa Simular para comenzar."
    pi_est = data["cum_pi"][max(step - 1, 0)] if step > 0 else np.nan
    txt = f"Puntos mostrados: {step} | π estimado: {pi_est:.6f}" if step > 0 else "Puntos mostrados: 0"
    return figure_integral(data, step), figure_integral_convergence(data, step), txt


# ============================================================
# Coprime callbacks
# ============================================================


@app.callback(
    Output("coprime-store", "data"),
    Output("coprime-step", "data"),
    Input("coprime-simulate", "n_clicks"),
    State("coprime-n", "value"),
    State("coprime-maxint", "value"),
    prevent_initial_call=True,
)
def coprime_simulate(_, n, maxint):
    data = simulate_coprimes(int(n), int(maxint))
    return data, 0


@app.callback(
    Output("coprime-interval", "disabled"),
    Output("coprime-interval", "interval"),
    Input("coprime-play", "n_clicks"),
    Input("coprime-pause", "n_clicks"),
    Input("coprime-speed", "value"),
    State("coprime-interval", "disabled"),
)
def coprime_control(_, __, speed, disabled):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else None
    return interval_state(trig, disabled), speed


@app.callback(
    Output("coprime-step", "data", allow_duplicate=True),
    Input("coprime-interval", "n_intervals"),
    Input("coprime-reset", "n_clicks"),
    State("coprime-step", "data"),
    State("coprime-store", "data"),
    prevent_initial_call=True,
)
def coprime_stepper(_, __, step, data):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0]
    if trig == "coprime-reset":
        return 0
    if not data:
        return step
    return min(step + 10, len(data["a"]))


@app.callback(
    Output("coprime-graph", "figure"),
    Output("coprime-convergence", "figure"),
    Output("coprime-text", "children"),
    Input("coprime-store", "data"),
    Input("coprime-step", "data"),
)
def coprime_render(data, step):
    if not data:
        return empty_figure("Coprimos"), empty_figure("Convergencia"), "Pulsa Simular para comenzar."
    pi_est = data["cum_pi"][max(step - 1, 0)] if step > 0 else np.nan
    txt = f"Pares mostrados: {step} | π estimado: {pi_est:.6f}" if step > 0 else "Pares mostrados: 0"
    return figure_coprimes_grid(data, step), figure_coprimes_convergence(data, step), txt


# ============================================================
# Coin callbacks
# ============================================================


@app.callback(
    Output("coins-store", "data"),
    Output("coins-step", "data"),
    Input("coins-simulate", "n_clicks"),
    State("coins-n", "value"),
    prevent_initial_call=True,
)
def coins_simulate(_, n):
    data = simulate_coin_sequences(int(n))
    return data, 0


@app.callback(
    Output("coins-interval", "disabled"),
    Output("coins-interval", "interval"),
    Input("coins-play", "n_clicks"),
    Input("coins-pause", "n_clicks"),
    Input("coins-speed", "value"),
    State("coins-interval", "disabled"),
)
def coins_control(_, __, speed, disabled):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else None
    return interval_state(trig, disabled), speed


@app.callback(
    Output("coins-step", "data", allow_duplicate=True),
    Input("coins-interval", "n_intervals"),
    Input("coins-reset", "n_clicks"),
    State("coins-step", "data"),
    State("coins-store", "data"),
    prevent_initial_call=True,
)
def coins_stepper(_, __, step, data):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0]
    if trig == "coins-reset":
        return 0
    if not data:
        return step
    return min(step + 1, len(data["segments"]))


@app.callback(
    Output("coins-graph", "figure"),
    Output("coins-cards", "children"),
    Output("coins-text", "children"),
    Input("coins-store", "data"),
    Input("coins-step", "data"),
)
def coins_render(data, step):
    if not data:
        return empty_figure("Monedas"), html.Div("Pulsa Simular para comenzar."), ""
    if data["num_segments"] == 0:
        return empty_figure("Monedas"), html.Div("No hubo secuencias cerradas; prueba con más lanzamientos."), ""
    y = [seg["ratio"] for seg in data["segments"][:step]]
    pi_est = 4 * np.mean(y) if y else np.nan
    txt = f"Secuencias cerradas mostradas: {step} | π estimado: {pi_est:.6f}" if step > 0 else "Secuencias mostradas: 0"
    return figure_coin_sequences(data, step), coin_sequence_cards(data, step), txt


# ============================================================
# Random walk callbacks
# ============================================================


@app.callback(
    Output("rw-store", "data"),
    Output("rw-step", "data"),
    Input("rw-simulate", "n_clicks"),
    State("rw-n", "value"),
    State("rw-m", "value"),
    prevent_initial_call=True,
)
def rw_simulate(_, n, m):
    data = simulate_random_walk(int(n), int(m))
    return data, 0


@app.callback(
    Output("rw-interval", "disabled"),
    Output("rw-interval", "interval"),
    Input("rw-play", "n_clicks"),
    Input("rw-pause", "n_clicks"),
    Input("rw-speed", "value"),
    State("rw-interval", "disabled"),
)
def rw_control(_, __, speed, disabled):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else None
    return interval_state(trig, disabled), speed


@app.callback(
    Output("rw-step", "data", allow_duplicate=True),
    Input("rw-interval", "n_intervals"),
    Input("rw-reset", "n_clicks"),
    State("rw-step", "data"),
    State("rw-store", "data"),
    prevent_initial_call=True,
)
def rw_stepper(_, __, step, data):
    trig = callback_context.triggered[0]["prop_id"].split(".")[0]
    if trig == "rw-reset":
        return 0
    if not data:
        return step
    return min(step + 1, len(data["paths"]))


@app.callback(
    Output("rw-graph", "figure"),
    Output("rw-convergence", "figure"),
    Output("rw-text", "children"),
    Input("rw-store", "data"),
    Input("rw-step", "data"),
)
def rw_render(data, step):
    if not data:
        return empty_figure("Random walk"), empty_figure("Convergencia"), "Pulsa Simular para comenzar."
    valid_vals = [v for v in data["cum_pi"][:step] if not (v is None or (isinstance(v, float) and np.isnan(v)))]
    returns = int(sum(data["returns"][:step])) if step > 0 else 0
    pi_est = valid_vals[-1] if valid_vals else float("nan")
    txt = (
        f"Caminatas mostradas: {step} | Regresos exactos al origen: {returns} | 2m={2 * data['m']} pasos"
        + (f" | π estimado: {pi_est:.6f}" if valid_vals else " | π estimado: aún no disponible")
    )
    return figure_random_walk_paths(data, step), figure_random_walk_convergence(data, step), txt


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(debug=True, host="0.0.0.0", port=port)
