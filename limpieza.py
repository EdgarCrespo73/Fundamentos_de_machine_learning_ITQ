"""
limpieza.py
Pipeline reproducible de limpieza y preparación del dataset
"Online Retail" (UCI / Kaggle "E-Commerce Data").

Uso:
    python limpieza.py --entrada data/original/online_retail_original.csv --salida data/procesado

Produce:
    online_retail_limpio.csv   -> ventas válidas, listas para análisis
    rfm_clientes.csv           -> tabla RFM por cliente (lista para K-Means)
    bitacora_cambios.csv       -> registro de cada transformación aplicada
    excluidos/*.csv            -> registros separados (no se pierde ninguno)
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Parámetros del negocio (documentados en el informe)
# ----------------------------------------------------------------------------
# Códigos que NO representan productos: envíos, comisiones, ajustes contables,
# descuentos, muestras y cargos bancarios.
CODIGOS_NO_PRODUCTO = {
    "POST", "DOT", "C2", "M", "D", "S", "B",
    "BANK CHARGES", "AMAZONFEE", "CRUK",
}
PREFIJO_VALES = "GIFT_"          # vales de regalo (gift_0001_10 ...)

# Nombres de país no estándar -> nombre estándar en inglés
MAPA_PAISES = {
    "EIRE": "Ireland",
    "RSA": "South Africa",
    "USA": "United States",
}

FORMATO_FECHA = "%m/%d/%Y %H:%M"   # ej.: 12/1/2010 8:26


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def md5_archivo(ruta: str | Path) -> str:
    """Huella MD5 del archivo para verificar que la entrada es la misma."""
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


class Bitacora:
    """Acumula cada paso de limpieza con su justificación y su efecto."""

    def __init__(self) -> None:
        self.registros: list[dict] = []

    def registrar(self, paso, accion, justificacion, antes, despues, afectados):
        self.registros.append({
            "paso": paso,
            "accion": accion,
            "justificacion": justificacion,
            "filas_antes": antes,
            "filas_despues": despues,
            "filas_afectadas": afectados,
        })

    def a_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.registros)


def cargar_original(ruta: str | Path) -> pd.DataFrame:
    """Lee el CSV original como texto para no perder ceros ni letras en los códigos."""
    df = pd.read_csv(
        ruta,
        encoding="ISO-8859-1",
        dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str,
               "Description": str, "Country": str, "InvoiceDate": str},
    )
    return df


# ----------------------------------------------------------------------------
# Pasos de limpieza
# ----------------------------------------------------------------------------
def p1_tipos_y_formato(df: pd.DataFrame, bit: Bitacora) -> pd.DataFrame:
    df = df.copy()
    n = len(df)

    # Fecha: texto -> datetime
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format=FORMATO_FECHA)
    bit.registrar("P1a", "InvoiceDate de texto a datetime",
                  "Permite calcular recencia, mes, día y hora", n, n, n)

    # CustomerID: la versión de Kaggle lo trae como 17850.0 -> '17850'
    original = df["CustomerID"].copy()
    df["CustomerID"] = df["CustomerID"].str.replace(r"\.0$", "", regex=True)
    cambiados = int((original.fillna("") != df["CustomerID"].fillna("")).sum())
    bit.registrar("P1b", "CustomerID como texto sin decimales",
                  "Es un identificador, no una cantidad; no debe promediarse",
                  n, n, cambiados)

    # StockCode: espacios y mayúsculas ('m' y 'M' son el mismo código)
    original = df["StockCode"].copy()
    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    bit.registrar("P1c", "StockCode recortado y en mayúsculas",
                  "Unifica códigos escritos distinto ('m' vs 'M')",
                  n, n, int((original != df["StockCode"]).sum()))

    # Description: espacios dobles y en extremos
    original = df["Description"].copy()
    df["Description"] = (df["Description"].str.strip()
                         .str.replace(r"\s+", " ", regex=True))
    cambiados = int((original.fillna("") != df["Description"].fillna("")).sum())
    bit.registrar("P1d", "Description sin espacios sobrantes",
                  "Evita que un mismo producto aparezca como dos textos distintos",
                  n, n, cambiados)

    # Country: nombres no estándar
    original = df["Country"].copy()
    df["Country"] = df["Country"].str.strip().replace(MAPA_PAISES)
    bit.registrar("P1e", "Country estandarizado (EIRE, RSA, USA)",
                  "Nombres oficiales facilitan cruces con otras fuentes",
                  n, n, int((original != df["Country"]).sum()))
    return df


def p2_duplicados(df: pd.DataFrame, bit: Bitacora) -> tuple[pd.DataFrame, pd.DataFrame]:
    antes = len(df)
    mascara = df.duplicated(keep="first")
    dups = df[mascara].copy()
    df = df[~mascara].copy()
    bit.registrar("P2", "Eliminar duplicados exactos (8 columnas iguales)",
                  "Misma factura, producto, cantidad, precio y minuto: doble registro del sistema",
                  antes, len(df), int(mascara.sum()))
    return df, dups


def p3_separar(df: pd.DataFrame, mascara: pd.Series, paso: str, accion: str,
               justificacion: str, bit: Bitacora) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa (no destruye) un grupo de filas y lo deja registrado."""
    antes = len(df)
    separado = df[mascara].copy()
    df = df[~mascara].copy()
    bit.registrar(paso, accion, justificacion, antes, len(df), int(mascara.sum()))
    return df, separado


def emparejar_anulaciones(ventas: pd.DataFrame, cancel: pd.DataFrame) -> pd.Index:
    """
    Busca, para cada línea cancelada, la venta original que anula:
    mismo cliente, mismo producto, misma cantidad (en positivo) y fecha anterior.
    Devuelve los índices de las ventas anuladas (emparejamiento 1 a 1).
    """
    c = cancel.dropna(subset=["CustomerID"]).copy()
    c["Qabs"] = -c["Quantity"]
    c = c.reset_index().rename(columns={"index": "idx_c", "InvoiceDate": "fecha_c"})

    v = ventas.dropna(subset=["CustomerID"]).copy()
    v = v.reset_index().rename(columns={"index": "idx_v", "InvoiceDate": "fecha_v"})

    m = c[["idx_c", "CustomerID", "StockCode", "Qabs", "fecha_c"]].merge(
        v[["idx_v", "CustomerID", "StockCode", "Quantity", "fecha_v"]],
        left_on=["CustomerID", "StockCode", "Qabs"],
        right_on=["CustomerID", "StockCode", "Quantity"],
    )
    m = m[m["fecha_v"] <= m["fecha_c"]].sort_values(["idx_c", "fecha_v"],
                                                    ascending=[True, False])
    # Emparejamiento voraz: cada cancelación toma la venta previa más reciente
    usados, anuladas = set(), []
    for idx_c, grupo in m.groupby("idx_c", sort=False):
        for idx_v in grupo["idx_v"]:
            if idx_v not in usados:
                usados.add(idx_v)
                anuladas.append(idx_v)
                break
    return pd.Index(anuladas)


def marcar_atipicos_iqr(serie: pd.Series, k: float = 1.5) -> pd.Series:
    """Regla de Tukey sobre log(x): marca, no elimina."""
    x = np.log(serie)
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)


# ----------------------------------------------------------------------------
# Pipeline completo
# ----------------------------------------------------------------------------
def limpiar(df_original: pd.DataFrame) -> dict:
    bit = Bitacora()
    excluidos: dict[str, pd.DataFrame] = {}

    df = p1_tipos_y_formato(df_original, bit)
    df, excluidos["duplicados"] = p2_duplicados(df, bit)

    # P3: cancelaciones (factura que empieza con 'C')
    df, excluidos["cancelaciones"] = p3_separar(
        df, df["InvoiceNo"].str.startswith("C"), "P3",
        "Separar cancelaciones (InvoiceNo con prefijo 'C')",
        "Son devoluciones, no ventas; se guardan aparte para análisis de devoluciones", bit)

    # P4: ajustes contables de deuda incobrable (prefijo 'A')
    df, excluidos["ajustes_contables"] = p3_separar(
        df, df["InvoiceNo"].str.startswith("A"), "P4",
        "Separar ajustes de deuda incobrable (prefijo 'A')",
        "Asientos contables sin producto ni cliente", bit)

    # P5: códigos que no son productos
    es_no_producto = (df["StockCode"].isin(CODIGOS_NO_PRODUCTO)
                      | df["StockCode"].str.startswith(PREFIJO_VALES))
    df, excluidos["cargos_no_producto"] = p3_separar(
        df, es_no_producto, "P5",
        "Separar envíos, comisiones, descuentos, muestras y vales",
        "No describen compra de mercadería; distorsionan precio y cantidad", bit)

    # P6: precio <= 0 o cantidad <= 0 restantes (ajustes de inventario)
    df, excluidos["ajustes_inventario"] = p3_separar(
        df, (df["UnitPrice"] <= 0) | (df["Quantity"] <= 0), "P6",
        "Separar líneas con precio o cantidad <= 0 sin ser cancelación",
        "Notas de inventario ('damaged', 'check', 'found'): no generan ingreso", bit)

    # P7: ventas anuladas posteriormente por una cancelación idéntica
    idx_anuladas = emparejar_anulaciones(df, excluidos["cancelaciones"])
    df, excluidos["ventas_anuladas"] = p3_separar(
        df, df.index.isin(idx_anuladas), "P7",
        "Separar ventas revertidas por una cancelación exacta",
        "Ej.: 80.995 unidades vendidas y anuladas el mismo día; no fueron ventas reales", bit)

    # P8: descripción faltante y descripción estándar por código
    antes = len(df)
    faltantes = int(df["Description"].isna().sum())
    moda = (df.dropna(subset=["Description"])
              .groupby("StockCode")["Description"]
              .agg(lambda s: s.value_counts().index[0]))
    df["DescriptionStd"] = df["StockCode"].map(moda)
    df["Description"] = df["Description"].fillna(df["DescriptionStd"])
    distintos = int((df["Description"] != df["DescriptionStd"]).sum())
    bit.registrar("P8", "Crear DescriptionStd (descripción más frecuente por StockCode)",
                  f"Un código tenía varias descripciones; faltantes restantes: {faltantes}",
                  antes, len(df), distintos)

    # P9: cliente no identificado -> se conserva y se marca
    df["HasCustomerID"] = df["CustomerID"].notna()
    bit.registrar("P9", "Marcar ventas sin CustomerID (no se eliminan)",
                  "Son ventas reales (compras de invitados); cuentan para ingresos "
                  "pero no para segmentar clientes", len(df), len(df),
                  int((~df["HasCustomerID"]).sum()))

    # P10: atípicos -> se marcan, no se eliminan
    df["IsQtyOutlier"] = marcar_atipicos_iqr(df["Quantity"])
    df["IsPriceOutlier"] = marcar_atipicos_iqr(df["UnitPrice"])
    bit.registrar("P10", "Marcar atípicos de cantidad y precio (IQR sobre log)",
                  "Los mayoristas compran volúmenes altos legítimos; se marca para que "
                  "cada modelo decida", len(df), len(df),
                  int((df["IsQtyOutlier"] | df["IsPriceOutlier"]).sum()))

    # P11: variables derivadas
    df["TotalPrice"] = (df["Quantity"] * df["UnitPrice"]).round(2)
    df["InvoiceYear"] = df["InvoiceDate"].dt.year
    df["InvoiceMonth"] = df["InvoiceDate"].dt.month
    df["InvoiceYearMonth"] = df["InvoiceDate"].dt.strftime("%Y-%m")
    df["InvoiceDayOfWeek"] = df["InvoiceDate"].dt.day_of_week   # 0 = lunes
    df["InvoiceHour"] = df["InvoiceDate"].dt.hour
    bit.registrar("P11", "Crear TotalPrice y variables de fecha",
                  "Ingreso por línea y estacionalidad son insumos de RFM y del EDA",
                  len(df), len(df), len(df))

    df = df.sort_values(["InvoiceDate", "InvoiceNo"]).reset_index(drop=True)

    # Control de integridad: ninguna fila se pierde sin quedar registrada
    total = len(df) + sum(len(x) for x in excluidos.values())
    assert total == len(df_original), "Filas perdidas sin registro"

    return {"limpio": df, "excluidos": excluidos, "bitacora": bit.a_dataframe()}


def construir_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla RFM por cliente + versión transformada para K-Means."""
    d = df[df["HasCustomerID"]]
    fecha_ref = d["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = d.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (fecha_ref - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
        Country=("Country", lambda s: s.value_counts().index[0]),
    ).reset_index()
    rfm["Monetary"] = rfm["Monetary"].round(2)

    # Transformación para K-Means: log1p reduce asimetría; z-score iguala escalas
    for col in ["Recency", "Frequency", "Monetary"]:
        x = np.log1p(rfm[col])
        rfm[f"{col}_log_z"] = ((x - x.mean()) / x.std(ddof=0)).round(6)
    return rfm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entrada", default="data/original/online_retail_original.csv")
    ap.add_argument("--salida", default="data/procesado")
    args = ap.parse_args()

    salida = Path(args.salida)
    (salida / "excluidos").mkdir(parents=True, exist_ok=True)

    print("MD5 de la entrada:", md5_archivo(args.entrada))
    res = limpiar(cargar_original(args.entrada))

    res["limpio"].to_csv(salida / "online_retail_limpio.csv", index=False, lineterminator="\n")
    construir_rfm(res["limpio"]).to_csv(salida / "rfm_clientes.csv", index=False, lineterminator="\n")
    res["bitacora"].to_csv(salida / "bitacora_cambios.csv", index=False, lineterminator="\n")
    for nombre, tabla in res["excluidos"].items():
        tabla.to_csv(salida / "excluidos" / f"{nombre}.csv", index=False, lineterminator="\n")

    print(res["bitacora"][["paso", "accion", "filas_afectadas", "filas_despues"]]
          .to_string(index=False))
    print("Filas limpias:", len(res["limpio"]))


if __name__ == "__main__":
    main()
