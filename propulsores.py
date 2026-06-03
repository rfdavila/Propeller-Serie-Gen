"""
================================================================================
  propulsores.py
  CAPA FÍSICA — Modelos matemáticos de hélices marinas
================================================================================
  Contiene las clases que evalúan los coeficientes hidrodinámicos
  (KT, KQ, η) de cada familia de hélices a partir de sus polinomios
  de regresión.

  Clases disponibles
  ------------------
  SerieKaplan  Kaplan KA 4-70 y KA 5-75 con tobera 19A.
               Los valores de afac y z se leen automáticamente de la
               biblioteca según el tipo seleccionado.
  SerieB       Wageningen Serie B y Serie Gawn.
               Misma ecuación polinómica; el parámetro `tipo` selecciona
               el juego de coeficientes. La corrección de Reynolds sólo
               se aplica a SERIE_B.


  Referencias
  -----------
  - Birk (2019). Fundamentals of Ship Hydrodynamics. Wiley.
  - Oosterveld & van Oossanen (1975). Wageningen B-Series.
  - Kuiper (1992). The Wageningen Propeller Series.
  - Lindgren (1961). KCA Series data.
================================================================================
"""

from math import pi, log10
import numpy as np
import biblioteca_coeficientes as coefs


# ─────────────────────────────────────────────────────────────────────────────
# CLASE: SerieKaplan
# ─────────────────────────────────────────────────────────────────────────────

class SerieKaplan:
    """
    Modelo hidrodinámico de hélices Kaplan KA 4-70 y KA 5-75
    con tobera aceleradora 19A.

    Los parámetros afac (Ae/A0) y z (número de palas) son constantes
    fijas de cada variante y se leen automáticamente de LIMITES_SERIES
    en la biblioteca de coeficientes.

    Parámetros del constructor
    --------------------------
    pfac : float
        Relación paso-diámetro P/D (rango válido 0.6 – 1.4).
    tipo : str
        Variante Kaplan a utilizar.
        'KAPLAN_KA470_19A' → KA 4-70 en tobera 19A  (afac=0.70, z=4).
        'KAPLAN_KA575_19A' → KA 5-75 en tobera 19A  (afac=0.75, z=5).
        Default: 'KAPLAN_KA470_19A'.
    con_tobera : bool
        True  → empuje total hélice + tobera (KT = KTP).
        False → empuje sólo palas sin tobera  (KT = KTP – KTN).
        Default: True.

    Atributos de solo lectura
    -------------------------
    afac : float  Relación de área expandida (constante de la serie).
    z    : int    Número de palas (constante de la serie).
    """

    _MATRICES = {
        'KAPLAN_KA470_19A': coefs.COEF_KAPLAN_KA470_19A,
        'KAPLAN_KA575_19A': coefs.COEF_KAPLAN_KA575_19A,
    }

    def __init__(self, pfac: float, tipo: str = 'KAPLAN_KA470_19A',
                 con_tobera: bool = True):
        if tipo not in self._MATRICES:
            raise ValueError(
                f"Tipo Kaplan desconocido: '{tipo}'. "
                f"Opciones: {list(self._MATRICES.keys())}"
            )

        self.pfac       = pfac
        self.tipo       = tipo
        self.con_tobera = con_tobera

        # Leer afac y z de los límites de la serie (constantes fijas)
        lim        = coefs.LIMITES_SERIES[tipo]
        self.afac  = float(lim['afac'][0])
        self.z     = int(lim['z'][0])

        self.coefs = self._MATRICES[tipo]

    # ── Evaluación ────────────────────────────────────────────────────────────
    def evaluate(self, j_input):
        """
        Calcula KT, KQ y η para uno o varios valores del coeficiente de avance J.

        Parámetros
        ----------
        j_input : float o array-like
            Coeficiente de avance J = Va / (n·D).

        Retorna
        -------
        (kt_final, kq, efic) : tuple[float|ndarray, ...]
            kt_final : Coeficiente de empuje KT.
            kq       : Coeficiente de torque KQ.
            efic     : Eficiencia η = J·KT / (2π·KQ).
        """
        j_values   = np.atleast_1d(np.asarray(j_input, dtype=float))
        j_expanded = j_values[:, np.newaxis]

        exp_pd = self.coefs[:, 0]
        exp_j  = self.coefs[:, 1]

        ktp = np.sum(
            self.coefs[:, 2] * (self.pfac ** exp_pd) * (j_expanded ** exp_j),
            axis=1
        )
        ktn = np.sum(
            self.coefs[:, 3] * (self.pfac ** exp_pd) * (j_expanded ** exp_j),
            axis=1
        )
        kq = np.sum(
            self.coefs[:, 4] * (self.pfac ** exp_pd) * (j_expanded ** exp_j),
            axis=1
        )

        kt_final = ktp if self.con_tobera else (ktp - ktn)

        efic = np.divide(
            j_values * kt_final,
            2.0 * pi * kq,
            where=(kq != 0),
            out=np.zeros_like(kq)
        )

        if np.isscalar(j_input) or len(j_values) == 1:
            return float(kt_final[0]), float(kq[0]), float(efic[0])
        return kt_final, kq, efic


# ─────────────────────────────────────────────────────────────────────────────
# CLASE: SerieB  (Wageningen Serie B y Serie Gawn)
# ─────────────────────────────────────────────────────────────────────────────

class SerieB:
    """
    Modelo hidrodinámico de hélices Wageningen Serie B y Serie Gawn.

    Ambas series comparten la misma forma polinómica:
        KT o KQ = Σ C · J^s · (P/D)^t · (Ae/Ao)^u · Z^v

    El parámetro `tipo` selecciona el juego de coeficientes.
    La corrección de Reynolds (Birk, 2019) sólo se aplica cuando
    tipo == 'SERIE_B' y Re > 2×10⁶.

    Parámetros del constructor
    --------------------------
    pfac : float
        Relación paso-diámetro P/D.
    afac : float
        Relación de área expandida Ae/Ao (EAR).
    z    : int
        Número de palas.
    re   : float
        Número de Reynolds en sección 0.75R.
        Sólo relevante para SERIE_B; para GAWN pasar 2e6 (sin efecto).
    tipo : str
        'SERIE_B' → coeficientes Wageningen B (default).
        'GAWN'    → coeficientes Gawn Series.
    """

    _KT_COEFS = {
        'SERIE_B': coefs.COEF_SERIE_B_KT,
        'GAWN':    coefs.COEF_GAWN_KT,
    }
    _KQ_COEFS = {
        'SERIE_B': coefs.COEF_SERIE_B_KQ,
        'GAWN':    coefs.COEF_GAWN_KQ,
    }

    def __init__(self, pfac: float, afac: float, z: int, re: float,
                 tipo: str = 'SERIE_B'):
        if tipo not in self._KT_COEFS:
            raise ValueError(
                f"Tipo SerieB desconocido: '{tipo}'. "
                f"Opciones: {list(self._KT_COEFS.keys())}"
            )

        self.pfac = pfac
        self.afac = afac
        self.z    = z
        self.re   = re
        self.tipo = tipo

        self.dkt = self._KT_COEFS[tipo]
        self.dkq = self._KQ_COEFS[tipo]

    # ── Evaluación ────────────────────────────────────────────────────────────
    def evaluate(self, j_input):
        """
        Calcula KT, KQ y η para uno o varios valores de J.

        Parámetros
        ----------
        j_input : float o array-like
            Coeficiente de avance J = Va / (n·D).

        Retorna
        -------
        (kt, kq, efic) : tuple[float|ndarray, ...]
        """
        j_values   = np.atleast_1d(np.asarray(j_input, dtype=float))
        j_expanded = j_values[:, np.newaxis]

        # Polinomio base: Σ C · J^s · (P/D)^t · (Ae/Ao)^u · Z^v
        kt = np.sum(
            self.dkt[:, 0]
            * (j_expanded  ** self.dkt[:, 1])
            * (self.pfac   ** self.dkt[:, 2])
            * (self.afac   ** self.dkt[:, 3])
            * (self.z      ** self.dkt[:, 4]),
            axis=1
        )
        kq = np.sum(
            self.dkq[:, 0]
            * (j_expanded  ** self.dkq[:, 1])
            * (self.pfac   ** self.dkq[:, 2])
            * (self.afac   ** self.dkq[:, 3])
            * (self.z      ** self.dkq[:, 4]),
            axis=1
        )

        # Corrección de Reynolds — sólo para SERIE_B con Re > 2×10⁶
        if self.tipo == 'SERIE_B' and self.re > 2e6:
            log_re = log10(self.re) - 0.301   # log10(Re / 2e6)

            delkt = (
                0.000353485
                - 0.00333758  * self.afac * j_values**2
                - 0.00478125  * self.afac * self.pfac * j_values
                + 0.000257792 * log_re**2 * self.afac * j_values**2
                + 0.0000643192* log_re * self.pfac**6 * j_values**2
                - 0.0000110636* log_re**2 * self.pfac**6 * j_values**2
                - 0.0000276305* log_re**2 * self.z * self.afac * j_values**2
                + 0.0000954   * log_re * self.z * self.afac * self.pfac * j_values
                + 0.0000032049* log_re * self.z**2 * self.afac * self.pfac**3 * j_values
            )
            delkq = (
                -0.000591412
                + 0.00696898  * self.pfac
                - 0.0000666654* self.z * self.pfac**6
                + 0.0160818   * self.afac**2
                - 0.000938091 * log_re * self.pfac
                - 0.00059593  * log_re * self.pfac**2
                + 0.0000782099* log_re**2 * self.pfac**2
                + 0.0000052199* log_re * self.z * self.afac * j_values**2
                - 0.00000088528*(log_re**2) * self.z * self.afac * self.pfac * j_values
                + 0.0000230171 * log_re * self.z * self.pfac**6
                - 0.00000184341*(log_re**2) * self.z * self.pfac**6
                - 0.00400252  * log_re * self.afac**2
                + 0.000220915 * log_re**2 * self.afac**2
            )
            kt = kt + delkt
            kq = kq + delkq

        efic = np.divide(
            j_values * kt,
            2.0 * pi * kq,
            where=(kq != 0),
            out=np.zeros_like(kq)
        )

        if np.isscalar(j_input) or len(j_values) == 1:
            return float(kt[0]), float(kq[0]), float(efic[0])
        return kt, kq, efic


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIÓN DE VALIDACIÓN DE CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def validar_configuracion_helice(prop_config: dict) -> tuple[bool, str]:
    """
    Valida que un diccionario de configuración contenga los campos mínimos
    necesarios para instanciar una hélice.

    Parámetros
    ----------
    prop_config : dict
        Debe contener al menos la clave 'tipo'. Campos adicionales
        requeridos según el tipo:
        - SERIE_B / GAWN       : pfac, afac, z
        - KAPLAN_KA470/575_19A : pfac

    Retorna
    -------
    (valido, mensaje) : tuple[bool, str]
        valido  : True si la configuración es correcta.
        mensaje : Descripción del error; cadena vacía si no hay error.
    """
    TIPOS_VALIDOS = (
        'SERIE_B', 'GAWN',
        'KAPLAN_KA470_19A', 'KAPLAN_KA575_19A',
    )
    CAMPOS_REQUERIDOS = {
        'SERIE_B':          ('pfac', 'afac', 'z'),
        'GAWN':             ('pfac', 'afac', 'z'),
        'KAPLAN_KA470_19A': ('pfac',),
        'KAPLAN_KA575_19A': ('pfac',),
    }

    tipo = prop_config.get('tipo')
    if tipo not in TIPOS_VALIDOS:
        return False, (
            f"Tipo de hélice desconocido: '{tipo}'. "
            f"Use uno de: {TIPOS_VALIDOS}."
        )

    for campo in CAMPOS_REQUERIDOS[tipo]:
        if campo not in prop_config:
            return False, (
                f"Falta el campo '{campo}' en prop_config para tipo '{tipo}'."
            )

    return True, ""
