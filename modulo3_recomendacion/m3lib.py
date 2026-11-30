"""Funciones del Módulo 3: datos, partición sin fuga, métricas de ranking, modelos de referencia y
recomendador neuronal de dos torres. Los notebooks y la aplicación solo llaman a estas funciones;
los parámetros salen de config/modulo3.yaml.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAW = AQUI / "data" / "raw"
PROC = AQUI / "data" / "processed"
MODELOS = AQUI / "models"
FIGURAS = AQUI / "figures"
RESULTADOS = AQUI / "results"

TIPOS = ["Adventure", "Beach", "City", "Historical", "Nature"]
PREF_A_TIPO = {"Beaches": "Beach", "Adventure": "Adventure", "City": "City", "Historical": "Historical",
               "Nature": "Nature"}
NOMBRES_TIPO = {"Adventure": "Aventura", "Beach": "Playa", "City": "Ciudad", "Historical": "Histórico",
                "Nature": "Naturaleza"}

ARCHIVOS = {"destinos": "Expanded_Destinations.csv", "usuarios": "Final_Updated_Expanded_Users.csv",
            "historial": "Final_Updated_Expanded_UserHistory.csv", "resenas": "Final_Updated_Expanded_Reviews.csv"}


# ---------------------------------------------------------------- datos

def descargar(cfg: dict) -> Path:
    """Descarga la versión 1 del conjunto con el cliente oficial `kagglehub` (los conjuntos públicos no
    requieren credenciales), copia los CSV a data/raw y verifica el SHA-256 de cada uno."""
    RAW.mkdir(parents=True, exist_ok=True)
    esperado = cfg["datos"]["sha256"]
    if not all((RAW / f).exists() for f in esperado):
        import kagglehub

        origen = Path(kagglehub.dataset_download(cfg["datos"]["kaggle"]))
        for f in esperado:
            shutil.copy2(origen / f, RAW / f)
    for f, sha in esperado.items():
        real = hashlib.sha256((RAW / f).read_bytes()).hexdigest()
        if real != sha:
            raise ValueError(f"{f}: SHA-256 distinto ({real}); la fuente cambió, revisar antes de seguir")
    return RAW


def leer_crudos(carpeta: Path = RAW) -> dict[str, pd.DataFrame]:
    return {k: pd.read_csv(carpeta / v) for k, v in ARCHIVOS.items()}


def preparar(crudos: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Tablas procesadas con índices 0..n-1 (`usuario`, `item`) para los modelos.

    - destinos: atributos de contenido. `Popularity` es un atributo publicado del destino, no un
      conteo de interacciones, así que se puede usar sin fuga.
    - usuarios: se descartan nombre y correo (no aportan y son datos personales, aunque ficticios).
      Las preferencias se llevan al vocabulario de `Type` (Beaches → Beach).
    - interacciones: unión de visitas y reseñas, una fila por par (usuario, destino).
    """
    de = crudos["destinos"].sort_values("DestinationID").reset_index(drop=True)
    destinos = pd.DataFrame({"item": np.arange(len(de)), "destino_id": de["DestinationID"], "nombre": de["Name"],
                             "estado": de["State"], "tipo": de["Type"], "popularidad": de["Popularity"],
                             "mejor_epoca": de["BestTimeToVisit"]})
    us = crudos["usuarios"].sort_values("UserID").reset_index(drop=True)
    prefs = us["Preferences"].map(lambda s: "|".join(sorted(PREF_A_TIPO[p.strip()] for p in s.split(","))))
    usuarios = pd.DataFrame({"usuario": np.arange(len(us)), "usuario_id": us["UserID"], "preferencias": prefs,
                             "genero": us["Gender"], "adultos": us["NumberOfAdults"],
                             "ninos": us["NumberOfChildren"]})
    h = crudos["historial"].rename(columns={"UserID": "usuario_id", "DestinationID": "destino_id",
                                            "VisitDate": "fecha", "ExperienceRating": "calificacion"})
    r = crudos["resenas"].rename(columns={"UserID": "usuario_id", "DestinationID": "destino_id",
                                          "Rating": "calificacion", "ReviewText": "texto"})
    h["fuente"], r["fuente"] = "historial", "resena"
    cols = ["usuario_id", "destino_id", "fuente", "calificacion", "fecha", "texto"]
    todo = pd.concat([h.reindex(columns=cols), r.reindex(columns=cols)], ignore_index=True)
    # un par (usuario, destino) cuenta una vez aunque aparezca en las dos fuentes
    inter = (todo.groupby(["usuario_id", "destino_id"], as_index=False)
             .agg(fuente=("fuente", lambda s: "+".join(sorted(set(s)))), calificacion=("calificacion", "mean"),
                  fecha=("fecha", "first"), texto=("texto", "first")))
    inter = inter.merge(usuarios[["usuario_id", "usuario"]], on="usuario_id", validate="many_to_one")
    inter = inter.merge(destinos[["destino_id", "item"]], on="destino_id", validate="many_to_one")
    return {"destinos": destinos, "usuarios": usuarios,
            "interacciones": inter[["usuario", "item", "usuario_id", "destino_id", "fuente", "calificacion",
                                    "fecha", "texto"]]}


def guardar_procesados(tablas: dict[str, pd.DataFrame]) -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    for k, df in tablas.items():
        df.to_csv(PROC / f"{k}.csv", index=False)


def cargar() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(usuarios, destinos, interacciones); si existe la partición, la trae en la columna `particion`."""
    usuarios = pd.read_csv(PROC / "usuarios.csv")
    destinos = pd.read_csv(PROC / "destinos.csv")
    inter = pd.read_csv(PROC / "interacciones.csv")
    if (PROC / "particion.csv").exists():
        part = pd.read_csv(PROC / "particion.csv")
        inter = inter.merge(part, on=["usuario", "item"], how="left", validate="one_to_one")
    return usuarios, destinos, inter


def plantar_senal(inter: pd.DataFrame, usuarios: pd.DataFrame, destinos: pd.DataFrame, fuerza: float,
                  semilla: int = 0) -> pd.DataFrame:
    """Control positivo: con probabilidad `fuerza`, cada interacción se reasigna a un destino al azar
    de un tipo que el usuario prefiere (ponderado por el atributo de popularidad). Conserva cuántas
    interacciones tiene cada usuario. Sirve para comprobar que el pipeline detecta una señal real."""
    rng = np.random.default_rng(semilla)
    pref = usuarios.set_index("usuario")["preferencias"].str.split("|").to_dict()
    por_tipo = {t: g["item"].to_numpy() for t, g in destinos.groupby("tipo")}
    peso = {t: (lambda w: w / w.sum())(np.exp(destinos.set_index("item").loc[v, "popularidad"].to_numpy()))
            for t, v in por_tipo.items()}
    out = inter[["usuario", "item"]].copy()
    nuevos = []
    for u, i in zip(out["usuario"], out["item"]):
        if rng.random() < fuerza:
            t = pref[u][rng.integers(len(pref[u]))]
            i = int(rng.choice(por_tipo[t], p=peso[t]))
        nuevos.append(i)
    out["item"] = nuevos
    return out.drop_duplicates(["usuario", "item"]).reset_index(drop=True)


# ---------------------------------------------------------------- partición

def particionar(inter: pd.DataFrame, min_prueba: int = 2, min_val: int = 3, semilla: int = 42) -> pd.DataFrame:
    """Retención por usuario. Las fechas no sirven para un corte temporal (solo hay 3 fechas, asignadas
    en ciclo según el número de fila, y las reseñas no tienen fecha), así que por cada usuario con
    >= min_prueba interacciones se separa una al azar para prueba y, si tiene >= min_val, otra para
    validación. Ninguna interacción queda en dos particiones."""
    rng = np.random.default_rng(semilla)
    part = np.full(len(inter), "entrenamiento", dtype=object)
    for _, idx in inter.groupby("usuario").indices.items():
        idx = rng.permutation(idx)
        if len(idx) >= min_prueba:
            part[idx[0]] = "prueba"
        if len(idx) >= min_val:
            part[idx[1]] = "validacion"
    return inter[["usuario", "item"]].assign(particion=part)


def verificar_particion(inter: pd.DataFrame) -> pd.DataFrame:
    """Comprobaciones de fuga: pares únicos, intersección entre particiones vacía y usuarios de
    prueba/validación con al menos una interacción de entrenamiento."""
    pares = {p: set(zip(g["usuario"], g["item"])) for p, g in inter.groupby("particion")}
    ent_u = set(inter.loc[inter["particion"] == "entrenamiento", "usuario"])
    filas = [{"verificacion": "pares (usuario, destino) duplicados", "valor": int(inter.duplicated(["usuario", "item"]).sum())}]
    for a in pares:
        for b in pares:
            if a < b:
                filas.append({"verificacion": f"pares en {a} y {b}", "valor": len(pares[a] & pares[b])})
    for p in ["validacion", "prueba"]:
        us = set(inter.loc[inter["particion"] == p, "usuario"])
        filas.append({"verificacion": f"usuarios de {p} sin entrenamiento", "valor": len(us - ent_u)})
    return pd.DataFrame(filas)


def matriz(inter: pd.DataFrame, n_usuarios: int, n_items: int):
    """Matriz binaria dispersa usuario × destino."""
    from scipy.sparse import csr_matrix

    return csr_matrix((np.ones(len(inter), np.float32), (inter["usuario"], inter["item"])),
                      shape=(n_usuarios, n_items))


def items_por_usuario(inter: pd.DataFrame, n_usuarios: int) -> list[np.ndarray]:
    out = [np.empty(0, int) for _ in range(n_usuarios)]
    for u, g in inter.groupby("usuario")["item"]:
        out[u] = g.to_numpy()
    return out


# ---------------------------------------------------------------- ranking y métricas

def ordenar(puntajes: np.ndarray, excluir: list[np.ndarray] | None = None, k: int = 20,
            semilla: int = 0) -> np.ndarray:
    """Top-k por fila. Excluye los destinos ya vistos (entrenamiento) y rompe empates al azar con
    semilla fija (sin romperlos, el orden del índice favorecería a los primeros destinos)."""
    P = np.array(puntajes, dtype=np.float64, copy=True)
    if excluir is not None:
        for r, ex in enumerate(excluir):
            if len(ex):
                P[r, ex] = -np.inf
    azar = np.random.default_rng(semilla).random(P.shape)
    orden = np.lexsort((azar, -P), axis=-1)
    return orden[:, :k]


def metricas_ranking(top: np.ndarray, relevantes: list[np.ndarray], Ks) -> pd.DataFrame:
    """Precision@K, Recall@K y NDCG@K (relevancia binaria) por usuario y K, en formato largo."""
    aciertos = np.array([np.isin(fila, rel) for fila, rel in zip(top, relevantes)], dtype=float)
    n_rel = np.array([len(r) for r in relevantes], dtype=float)
    desc = 1.0 / np.log2(np.arange(2, top.shape[1] + 2))
    filas = []
    for K in Ks:
        h = aciertos[:, :K]
        dcg = (h * desc[:K]).sum(1)
        idcg = np.array([desc[:int(min(n, K))].sum() for n in n_rel])
        filas.append(pd.DataFrame({"fila": np.arange(len(top)), "K": K, "precision": h.sum(1) / K,
                                   "recall": h.sum(1) / n_rel, "ndcg": dcg / idcg}))
    return pd.concat(filas, ignore_index=True)


def azar_esperado(K: int, n_candidatos: int) -> dict:
    """Valor esperado de las métricas para un ranking aleatorio con un solo relevante entre
    n_candidatos: P(posición = k) = 1/n_candidatos para cada k."""
    return {"recall": K / n_candidatos, "precision": 1 / n_candidatos,
            "ndcg": float(np.sum(1 / np.log2(np.arange(2, K + 2))) / n_candidatos)}


def cobertura(top: np.ndarray, n_items: int, K: int) -> float:
    """Proporción del catálogo que aparece en algún top-K."""
    return len(np.unique(top[:, :K])) / n_items


def gini(conteos: np.ndarray) -> float:
    """Gini de la frecuencia con que se recomienda cada destino (0 = uniforme, 1 = uno solo)."""
    x = np.sort(np.asarray(conteos, float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def concentracion(top: np.ndarray, n_items: int, K: int, pop_entrenamiento: np.ndarray) -> dict:
    """Cobertura, Gini y proporción de recomendaciones que van al 10 % de destinos más populares."""
    c = np.bincount(top[:, :K].ravel(), minlength=n_items)
    top10 = np.argsort(-pop_entrenamiento, kind="stable")[: max(1, n_items // 10)]
    return {"cobertura": cobertura(top, n_items, K), "gini": gini(c),
            "proporcion_top10pct": float(c[top10].sum() / c.sum())}


# ---------------------------------------------------------------- contexto de evaluación

class Contexto:
    """Todo lo que necesitan los modelos y la evaluación, calculado una vez a partir de la partición.
    Solo las interacciones de entrenamiento entran a `X`, `pop` y `vistos`."""

    def __init__(self, usuarios: pd.DataFrame, destinos: pd.DataFrame, inter: pd.DataFrame):
        self.usuarios, self.destinos, self.inter = usuarios, destinos, inter
        self.n_u, self.n_i = len(usuarios), len(destinos)
        tr = inter[inter["particion"] == "entrenamiento"]
        va = inter[inter["particion"] == "validacion"]
        te = inter[inter["particion"] == "prueba"]
        self.tr = tr
        self.X = matriz(tr, self.n_u, self.n_i)
        self.pop = np.asarray(self.X.sum(0)).ravel()
        self.vistos = items_por_usuario(tr, self.n_u)
        vis_val = items_por_usuario(va, self.n_u)
        self.vistos_val = [np.concatenate([a, b]) for a, b in zip(self.vistos, vis_val)]
        self.n_tr_usuario = np.array([len(v) for v in self.vistos])
        self.conocido_u = self.n_tr_usuario > 0
        self.conocido_i = self.pop > 0
        self.val_u = np.sort(va["usuario"].unique())
        self.val_rel = [vis_val[u] for u in self.val_u]
        rel_te = items_por_usuario(te, self.n_u)
        self.test_u = np.sort(te["usuario"].unique())
        self.test_rel = [rel_te[u] for u in self.test_u]

    def consulta(self, particion: str):
        """(usuarios, relevantes, excluidos). En prueba se excluye también lo de validación, que ya
        es historial conocido en el momento de recomendar."""
        if particion == "validacion":
            return self.val_u, self.val_rel, [self.vistos[u] for u in self.val_u]
        return self.test_u, self.test_rel, [self.vistos_val[u] for u in self.test_u]


def evaluar(modelo, ctx: Contexto, particion: str = "prueba", Ks=(10,), kmax: int | None = None):
    """Métricas por usuario (formato largo) y el top-k de cada usuario evaluado."""
    usuarios, rel, excl = ctx.consulta(particion)
    top = ordenar(modelo.puntuar(usuarios), excl, k=kmax or max(Ks))
    m = metricas_ranking(top, rel, Ks)
    m["usuario"] = usuarios[m["fila"].to_numpy()]
    return m.drop(columns="fila"), top


def resumen(m: pd.DataFrame) -> pd.DataFrame:
    return m.groupby("K")[["precision", "recall", "ndcg"]].mean()


# ---------------------------------------------------------------- modelos de referencia

def _desempate(destinos: pd.DataFrame) -> np.ndarray:
    """Atributo Popularity llevado a [0, 1): desempata sin superar nunca una diferencia de conteo."""
    p = destinos["popularidad"].to_numpy(float)
    return 0.999 * (p - p.min()) / (p.max() - p.min())


class Aleatorio:
    nombre, parametros = "Aleatorio", 0

    def __init__(self, n_items: int, semilla: int = 0):
        self.n_i, self.rng = n_items, np.random.default_rng(semilla)

    def puntuar(self, usuarios):
        return self.rng.random((len(usuarios), self.n_i))


class Popularidad:
    """Conteo de interacciones de entrenamiento por destino (no personalizado)."""
    nombre = "Popularidad"

    def __init__(self, ctx: Contexto | None = None, s: np.ndarray | None = None):
        self.s = s if s is not None else ctx.pop + _desempate(ctx.destinos)
        self.parametros = 0  # no tiene parámetros entrenables; guarda n_items conteos

    def puntuar(self, usuarios):
        return np.tile(self.s, (len(usuarios), 1))


class ContenidoPreferencias:
    """Basado en contenido: 1 si el tipo del destino está entre las preferencias declaradas del
    usuario, desempatado por el atributo Popularity. No usa interacciones: sirve para usuarios nuevos."""
    nombre, parametros = "Contenido (preferencias)", 0

    def __init__(self, usuarios: pd.DataFrame, destinos: pd.DataFrame):
        self.pref = usuarios["preferencias"].str.split("|").tolist()
        self.tipo = destinos["tipo"].to_numpy()
        self.d = _desempate(destinos)

    def puntuar_preferencias(self, prefs: list[str]) -> np.ndarray:
        return np.isin(self.tipo, prefs).astype(float) + self.d

    def puntuar(self, usuarios):
        return np.stack([self.puntuar_preferencias(self.pref[u]) for u in usuarios])


class ItemKNN:
    """Filtrado colaborativo por ítems: s(u, i) = Σ_{j ∈ I_u} sim(i, j), con similitud coseno entre
    columnas de la matriz de entrenamiento, conservando los `vecinos` más similares de cada destino."""
    nombre = "kNN ítems"

    def __init__(self, ctx: Contexto, vecinos: int = 50, S: np.ndarray | None = None):
        X = ctx.X.toarray()
        if S is None:   # si se pasa S (guardada), no se recalcula
            norma = np.sqrt(X.sum(0))
            S = (X.T @ X) / np.maximum(np.outer(norma, norma), 1e-12)
            np.fill_diagonal(S, 0.0)
            if vecinos < S.shape[0]:
                corte = -np.partition(-S, vecinos - 1, axis=0)[vecinos - 1]
                S = np.where(S >= np.maximum(corte, 1e-12)[None, :], S, 0.0)
        self.X, self.S = X, S
        self.d = 1e-6 * (ctx.pop + _desempate(ctx.destinos))  # empates (sin vecinos) → popularidad
        self.parametros = 0  # memoria: similitudes no nulas, no parámetros entrenables
        self.no_nulos = int((S > 0).sum())

    def puntuar(self, usuarios):
        return self.X[usuarios] @ self.S + self.d


class ALS:
    """Factorización de matrices para retroalimentación implícita (Hu, Koren y Volinsky, 2008):
    min Σ_ui c_ui (p_ui − x_uᵀ y_i)² + λ(Σ‖x_u‖² + Σ‖y_i‖²), con p_ui = 1 si hubo interacción y
    c_ui = 1 + α·r_ui. Mínimos cuadrados alternados con solución cerrada por fila."""
    nombre = "ALS (factorización)"

    def __init__(self, ctx: Contexto | None = None, factores=16, regularizacion=0.1, alpha=10.0, iteraciones=15,
                 semilla=0, U: np.ndarray | None = None, V: np.ndarray | None = None):
        if U is not None:   # factores guardados: no se reentrena
            self.U, self.V = U, V
        else:
            rng = np.random.default_rng(semilla)
            R, Rt = ctx.X.tocsr(), ctx.X.T.tocsr()
            self.U = rng.normal(0, 0.01, (ctx.n_u, factores))
            self.V = rng.normal(0, 0.01, (ctx.n_i, factores))
            for _ in range(iteraciones):
                self.U = self._paso(R, self.V, regularizacion, alpha)
                self.V = self._paso(Rt, self.U, regularizacion, alpha)
        self.parametros = int(self.U.size + self.V.size)

    @staticmethod
    def _paso(R, Y, reg, alpha):
        f = Y.shape[1]
        YtY = Y.T @ Y
        X = np.zeros((R.shape[0], f))
        for u in range(R.shape[0]):
            idx = R.indices[R.indptr[u]:R.indptr[u + 1]]
            if len(idx) == 0:
                continue
            c = 1.0 + alpha * R.data[R.indptr[u]:R.indptr[u + 1]]
            Yi = Y[idx]
            A = YtY + (Yi.T * (c - 1.0)) @ Yi + reg * np.eye(f)
            X[u] = np.linalg.solve(A, Yi.T @ c)
        return X

    def puntuar(self, usuarios):
        return self.U[usuarios] @ self.V.T


# ---------------------------------------------------------------- recomendador neuronal (dos torres)

def rasgos_perfil(preferencias, genero: str, adultos: int, ninos: int) -> np.ndarray:
    """Variables de contenido del usuario: preferencias (multi-hot sobre los 5 tipos), género,
    adultos y niños (escalados a ~[0, 1]). Sirve igual para usuarios existentes y perfiles nuevos."""
    x = [float(t in preferencias) for t in TIPOS]
    x += [float(genero == "Female"), (adultos - 1) / 1.0, ninos / 2.0]
    return np.array(x, np.float32)


def rasgos_usuario(usuarios: pd.DataFrame) -> np.ndarray:
    return np.stack([rasgos_perfil(p.split("|"), g, a, n) for p, g, a, n in
                     zip(usuarios["preferencias"], usuarios["genero"], usuarios["adultos"], usuarios["ninos"])])


def rasgos_destino(destinos: pd.DataFrame) -> np.ndarray:
    """Tipo (one-hot) y atributo Popularity estandarizado con el catálogo (metadato, no interacciones).
    Estado, nombre y mejor época están determinados por el tipo (5 lugares), así que no se repiten."""
    t = np.stack([(destinos["tipo"] == k).to_numpy(float) for k in TIPOS], 1)
    p = destinos["popularidad"].to_numpy(float)
    return np.hstack([t, ((p - p.mean()) / p.std())[:, None]]).astype(np.float32)


D_USUARIO, D_DESTINO = 8, 6   # longitud de rasgos_perfil y de rasgos_destino


def _torre(n_ids: int, d_x: int, dim: int, capas, dropout: float):
    import torch
    from torch import nn

    class Torre(nn.Module):
        """[embedding del ID ; variables de contenido] → MLP → vector de dimensión `dim`.
        El ID 0 es "desconocido": vector nulo fijo, así la torre aprende a usar solo el contenido."""

        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_ids + 1, dim, padding_idx=0)
            nn.init.normal_(self.emb.weight, 0.0, 0.05)
            with torch.no_grad():
                self.emb.weight[0].zero_()
            bloques, d = [], dim + d_x
            for h in capas:
                bloques += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            bloques.append(nn.Linear(d, dim))
            self.mlp = nn.Sequential(*bloques)

        def forward(self, ids, x):
            return self.mlp(torch.cat([self.emb(ids), x], -1))

    return Torre()


def construir_dos_torres(n_u: int, n_i: int, hp: dict):
    """s(u, i) = f(u, x_u)ᵀ g(i, x_i). Producto punto (y no una MLP sobre la concatenación, como NCF)
    para precalcular los vectores de los destinos y puntuar un perfil nuevo con una multiplicación."""
    from torch import nn

    class DosTorres(nn.Module):
        def __init__(self):
            super().__init__()
            self.u = _torre(n_u, D_USUARIO, hp["dim"], hp["capas_torre"], hp["dropout"])
            self.i = _torre(n_i, D_DESTINO, hp["dim"], hp["capas_torre"], hp["dropout"])

        def forward(self, uid, xu, iid, xi):
            return (self.u(uid, xu) * self.i(iid, xi)).sum(-1)

    return DosTorres()


def contar_parametros(red) -> int:
    return sum(p.numel() for p in red.parameters() if p.requires_grad)


def perdida_ranking(sp, sn, tipo: str):
    """sp: [B] puntajes de positivos; sn: [B, n] de negativos muestreados.
    BPR (Rendle et al., 2009): −log σ(s_ui − s_uj), verosimilitud de que el positivo supere al negativo.
    BCE: −log σ(s_ui) − log(1 − σ(s_uj)), Bernoulli sobre positivos y negativos muestreados,
    promediada sobre todos los ejemplos (positivos y negativos)."""
    import torch.nn.functional as F

    if tipo == "bpr":
        return -F.logsigmoid(sp[:, None] - sn).mean()
    if tipo == "bce":
        return (F.softplus(-sp).sum() + F.softplus(sn).sum()) / (sp.numel() + sn.numel())
    raise ValueError(tipo)


class RecomendadorNeuronal:
    """Envuelve la red con sus entradas: rasgos de usuarios y destinos y el mapa de IDs
    (usuarios/destinos sin interacciones de entrenamiento usan el ID 0, "desconocido")."""
    nombre = "Dos torres (neuronal)"

    def __init__(self, red, usuarios, destinos, conocido_u, conocido_i, hp):
        import torch

        self.red, self.hp = red, hp
        self.XU = torch.tensor(rasgos_usuario(usuarios))
        self.XI = torch.tensor(rasgos_destino(destinos))
        self.conocido_u, self.conocido_i = np.asarray(conocido_u), np.asarray(conocido_i)
        self.uid = torch.tensor(np.where(self.conocido_u, np.arange(len(usuarios)) + 1, 0))
        self.iid = torch.tensor(np.where(self.conocido_i, np.arange(len(destinos)) + 1, 0))
        self.parametros = contar_parametros(red)

    def vectores_destinos(self) -> np.ndarray:
        import torch

        self.red.eval()
        with torch.no_grad():
            return self.red.i(self.iid, self.XI).numpy()

    def vectores_usuarios(self, usuarios, sin_id: bool = False) -> np.ndarray:
        import torch

        u = torch.tensor(np.array(usuarios, dtype=np.int64))   # copia: pandas 3 entrega arreglos de solo lectura
        ids = torch.zeros_like(u) if sin_id else self.uid[u]
        self.red.eval()
        with torch.no_grad():
            return self.red.u(ids, self.XU[u]).numpy()

    def puntuar(self, usuarios, sin_id: bool = False):
        return self.vectores_usuarios(usuarios, sin_id) @ self.vectores_destinos().T

    def puntuar_perfil(self, rasgos: np.ndarray) -> np.ndarray:
        """Perfil nuevo (sin historial): solo variables de contenido, ID desconocido."""
        import torch

        x = torch.as_tensor(np.atleast_2d(rasgos), dtype=torch.float32)
        self.red.eval()
        with torch.no_grad():
            zu = self.red.u(torch.zeros(len(x), dtype=torch.long), x).numpy()
        return zu @ self.vectores_destinos().T

    def guardar(self, ruta: Path, **extra) -> None:
        import torch

        ruta.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hp": self.hp, "estado": self.red.state_dict(), "conocido_u": self.conocido_u,
                    "conocido_i": self.conocido_i, **extra}, ruta)


def cargar_neuronal(ruta: Path, usuarios: pd.DataFrame, destinos: pd.DataFrame) -> RecomendadorNeuronal:
    import torch

    d = torch.load(ruta, map_location="cpu", weights_only=False)
    red = construir_dos_torres(len(usuarios), len(destinos), d["hp"])
    red.load_state_dict(d["estado"])
    rec = RecomendadorNeuronal(red.eval(), usuarios, destinos, d["conocido_u"], d["conocido_i"], d["hp"])
    rec.info = {k: v for k, v in d.items() if k != "estado"}
    return rec


def cargar_modelos(ctx: Contexto) -> dict:
    """Modelos guardados por los notebooks 03 y 04, listos para puntuar (no se reentrena nada).
    kNN necesita además el historial de entrenamiento de cada usuario, que sale del contexto."""
    from scipy.sparse import load_npz

    als = np.load(MODELOS / "als.npz")
    return {"Popularidad": Popularidad(s=np.load(MODELOS / "popularidad.npy")),
            "kNN ítems": ItemKNN(ctx, S=load_npz(MODELOS / "knn.npz").toarray()),
            "ALS": ALS(U=als["U"], V=als["V"]),
            "Dos torres": cargar_neuronal(MODELOS / "dos_torres.pt", ctx.usuarios, ctx.destinos)}


def entrenar_neuronal(ctx: Contexto, hp: dict, semilla: int = 42, K: int = 10, registro=None):
    """Entrena con negativos muestreados de nuevo en cada lote y parada temprana por la pérdida de
    validación (con negativos de validación fijos). Devuelve (RecomendadorNeuronal con los pesos de
    la mejor época, historial por época)."""
    import copy
    import time

    import torch

    from common.seeds import fijar_semilla

    fijar_semilla(semilla)
    rng = np.random.default_rng(semilla)
    red = construir_dos_torres(ctx.n_u, ctx.n_i, hp)
    rec = RecomendadorNeuronal(red, ctx.usuarios, ctx.destinos, ctx.conocido_u, ctx.conocido_i, hp)
    XU, XI, UID, IID = rec.XU, rec.XI, rec.uid, rec.iid
    u_tr = torch.tensor(ctx.tr["usuario"].to_numpy())
    i_tr = torch.tensor(ctx.tr["item"].to_numpy())
    va = ctx.inter[ctx.inter["particion"] == "validacion"]
    u_va, i_va = torch.tensor(va["usuario"].to_numpy()), torch.tensor(va["item"].to_numpy())
    n_neg = int(hp["negativos"])
    # Negativos: uniformes, o ∝ conteo^0.75 (Mikolov et al., 2013) para castigar más a los populares.
    # No se descartan los positivos del usuario: con densidad ~0.2 % la colisión es despreciable.
    p_neg = (ctx.pop + 1.0) ** 0.75 if hp["muestreo"] == "popularidad" else np.ones(ctx.n_i)
    p_neg = p_neg / p_neg.sum()
    j_va = torch.tensor(np.random.default_rng(12345).choice(ctx.n_i, (len(va), n_neg), p=p_neg))
    Opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[hp.get("optimizador", "adam")]
    opt = Opt(red.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    gen = torch.Generator().manual_seed(semilla)

    def ocultar(ids):
        return torch.where(torch.rand(ids.shape, generator=gen) < hp["dropout_id"], 0, ids)

    def puntajes(u, i, j, entrenando):
        uid, iid, jid = UID[u], IID[i], IID[j]
        if entrenando and hp["dropout_id"] > 0:
            uid, iid, jid = ocultar(uid), ocultar(iid), ocultar(jid)
        zu = red.u(uid, XU[u])
        sp = (zu * red.i(iid, XI[i])).sum(-1)
        sn = (zu[:, None, :] * red.i(jid, XI[j])).sum(-1)
        return sp, sn

    hist, mejor, estado, mejor_ep = [], np.inf, None, 0
    t0 = time.time()
    for ep in range(1, int(hp["epocas"]) + 1):
        red.train()
        perm = torch.randperm(len(u_tr), generator=gen)
        suma = 0.0
        for k in range(0, len(perm), int(hp["lote"])):
            b = perm[k:k + int(hp["lote"])]
            j = torch.tensor(rng.choice(ctx.n_i, (len(b), n_neg), p=p_neg))
            sp, sn = puntajes(u_tr[b], i_tr[b], j, True)
            loss = perdida_ranking(sp, sn, hp["perdida"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            suma += loss.item() * len(b)
        red.eval()
        with torch.no_grad():
            sp, sn = puntajes(u_va, i_va, j_va, False)
            l_val = perdida_ranking(sp, sn, hp["perdida"]).item()
        m, _ = evaluar(rec, ctx, "validacion", Ks=(K,))
        fila = {"epoca": ep, "perdida_ent": suma / len(perm), "perdida_val": l_val,
                "ndcg_val": m["ndcg"].mean(), "recall_val": m["recall"].mean()}
        hist.append(fila)
        if registro:
            registro(fila)
        if l_val < mejor - 1e-5:
            mejor, mejor_ep, estado = l_val, ep, copy.deepcopy(red.state_dict())
        elif ep - mejor_ep >= int(hp["paciencia"]):
            break
    red.load_state_dict(estado)
    red.eval()
    h = pd.DataFrame(hist)
    h["mejor"] = h["epoca"] == mejor_ep
    rec.segundos = time.time() - t0
    rec.mejor_epoca = mejor_ep
    return rec, h
