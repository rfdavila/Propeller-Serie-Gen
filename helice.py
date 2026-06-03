"""
================================================================================
  helice.py
  CAPA DE APLICACIÓN — Clase principal y verificación de límites
================================================================================
  Proporciona:
    - verificar_limites()  : comprueba que los parámetros estén dentro
                             del rango operativo de la serie.
    - Helice               : clase factory que instancia el modelo
                             adecuado según el tipo de hélice y expone
                             una interfaz uniforme para evaluate() y config.

  Tipos de hélice soportados
  --------------------------
  'SERIE_B'           → Wageningen Serie B (con corrección de Reynolds)
  'GAWN'              → Gawn Series
  'KAPLAN_KA470_19A'  → Kaplan KA 4-70 en tobera 19A
  'KAPLAN_KA575_19A'  → Kaplan KA 5-75 en tobera 19A


  Uso básico
  ----------
  >>> from helice import Helice
  >>> h = Helice('SERIE_B', pfac=1.0, afac=0.65, z=4, re=2e6)
  >>> kt, kq, eta = h.evaluate(0.7)
  >>> limites = h.verificar_limites()
  >>> cfg = h.config
================================================================================
"""

import numpy as np
import biblioteca_coeficientes as coefs
from propulsores import SerieB, SerieKaplan


# ─────────────────────────────────────────────────────────────────────────────
# NOMBRES DE PRESENTACIÓN (para UI y reportes)
# ─────────────────────────────────────────────────────────────────────────────

NOMBRE_SERIE = {
    'SERIE_B':          'Wageningen Serie B',
    'GAWN':             'Gawn Series',
    'KAPLAN_KA470_19A': 'Kaplan KA 4-70 / Tobera 19A',
    'KAPLAN_KA575_19A': 'Kaplan KA 5-75 / Tobera 19A',
}


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIÓN: verificar_limites
# ─────────────────────────────────────────────────────────────────────────────

def verificar_limites(tipo: str, pfac: float,
                      afac: float = None, z: int = None) -> dict:
    """
    Verifica que los parámetros estén dentro de los rangos operativos
    de la serie especificada, según LIMITES_SERIES en la biblioteca.

    Parámetros
    ----------
    tipo : str
        Clave de la serie (p. ej. 'SERIE_B', 'KCA', 'KAPLAN_KA470_19A').
    pfac : float
        Relación paso-diámetro P/D.
    afac : float, optional
        Relación de área expandida Ae/A0.
    z    : int, optional
        Número de palas.

    Retorna
    -------
    dict con claves:
        'valido'       : bool        — True si todos los parámetros están en rango.
        'advertencias' : list[str]   — Mensajes de advertencia.
        'tobera'       : str         — Tobera asociada (sólo series Kaplan).
        'limites'      : dict        — Copia de los límites de la serie.

    Raises
    ------
    ValueError
        Si `tipo` no existe en LIMITES_SERIES.
    """
    if tipo not in coefs.LIMITES_SERIES:
        raise ValueError(
            f"Serie '{tipo}' no reconocida. "
            f"Opciones: {list(coefs.LIMITES_SERIES.keys())}"
        )

    lim          = coefs.LIMITES_SERIES[tipo]
    advertencias = []

    # Verificar pfac
    pfac_min, pfac_max = lim['pfac']
    if not (pfac_min <= pfac <= pfac_max):
        advertencias.append(
            f"P/D = {pfac:.3f} fuera del rango válido [{pfac_min}, {pfac_max}]."
        )

    # Verificar afac (sólo si se proporcionó y la serie tiene el parámetro)
    if afac is not None and 'afac' in lim:
        afac_min, afac_max = lim['afac']
        if not (afac_min <= afac <= afac_max):
            advertencias.append(
                f"Ae/A0 = {afac:.3f} fuera del rango válido [{afac_min}, {afac_max}]."
            )

    # Verificar z
    if z is not None and 'z' in lim:
        z_min, z_max = lim['z']
        if not (z_min <= z <= z_max):
            advertencias.append(
                f"Z = {z} fuera del rango válido [{z_min}, {z_max}]."
            )

    resultado = {
        'valido'       : len(advertencias) == 0,
        'advertencias' : advertencias,
        'limites'      : dict(lim),
    }
    if 'tobera' in lim:
        resultado['tobera'] = lim['tobera']

    return resultado


# ─────────────────────────────────────────────────────────────────────────────
# CLASE: Helice  (factory principal)
# ─────────────────────────────────────────────────────────────────────────────

class Helice:
    """
    Clase principal para crear y evaluar hélices de cualquier serie soportada.

    Actúa como factory: según el tipo seleccionado instancia internamente
    la clase de modelo correcta (SerieB, SerieKaplan o SerieKCA) y
    expone una interfaz uniforme.

    Parámetros del constructor
    --------------------------
    tipo : str
        Serie de hélice. Valores válidos:
        'SERIE_B', 'GAWN',
        'KAPLAN_KA470_19A', 'KAPLAN_KA575_19A'.
    pfac : float
        Relación paso-diámetro P/D.
    afac : float, optional
        Relación de área expandida Ae/A0.
        Obligatorio para SERIE_B y GAWN.
        Se obtiene automáticamente para series Kaplan.
    z    : int, optional
        Número de palas.
        Obligatorio para SERIE_B y GAWN.
        Se obtiene automáticamente para series Kaplan.
    re   : float, optional
        Número de Reynolds en sección 0.75R.
        Sólo afecta al cálculo en SERIE_B con Re > 2×10⁶.
        Default: 2e6.
    con_tobera : bool, optional
        True  → empuje total hélice + tobera.
        False → empuje sólo palas.
        Sólo relevante para series Kaplan. Default: True.

    Atributos públicos
    ------------------
    tipo, pfac, afac, z   Parámetros de configuración (todos los tipos).
    re                    Número de Reynolds (sólo SERIE_B; None en otros).
    con_tobera            Modo de tobera (sólo Kaplan; None en otros).
    """

    TIPOS_VALIDOS = (
        'SERIE_B', 'GAWN',
        'KAPLAN_KA470_19A', 'KAPLAN_KA575_19A',
    )

    def __init__(self, tipo: str, pfac: float,
                 afac: float = None, z: int = None,
                 re: float = 2e6, con_tobera: bool = True):

        if tipo not in self.TIPOS_VALIDOS:
            raise ValueError(
                f"Tipo '{tipo}' no reconocido. "
                f"Use uno de: {self.TIPOS_VALIDOS}"
            )

        self.tipo = tipo
        self.pfac = pfac

        if tipo in ('SERIE_B', 'GAWN'):
            if afac is None:
                raise ValueError(f"'afac' es obligatorio para tipo '{tipo}'.")
            if z is None:
                raise ValueError(f"'z' es obligatorio para tipo '{tipo}'.")
            self.afac       = afac
            self.z          = int(z)
            self.re         = re if tipo == 'SERIE_B' else None
            self.con_tobera = None
            self._modelo    = SerieB(pfac=pfac, afac=afac, z=self.z,
                                     re=re, tipo=tipo)

        else:  # KAPLAN_KA470_19A o KAPLAN_KA575_19A
            self._modelo    = SerieKaplan(pfac=pfac, tipo=tipo,
                                          con_tobera=con_tobera)
            # afac y z se leen del modelo (vienen de la biblioteca)
            self.afac       = self._modelo.afac
            self.z          = self._modelo.z
            self.re         = None
            self.con_tobera = con_tobera

    # ── Evaluación ────────────────────────────────────────────────────────────
    def evaluate(self, j_input):
        """
        Evalúa KT, KQ y eficiencia para uno o varios valores de J.

        Parámetros
        ----------
        j_input : float o array-like
            Coeficiente de avance J = Va / (n·D).

        Retorna
        -------
        (kt, kq, efic) : tuple[float|ndarray, float|ndarray, float|ndarray]
        """
        return self._modelo.evaluate(j_input)

    # ── Verificación de límites ───────────────────────────────────────────────
    def verificar_limites(self) -> dict:
        """
        Verifica que los parámetros de configuración estén dentro del rango
        operativo de la serie.

        Retorna
        -------
        dict — véase la documentación de la función verificar_limites().
        """
        return verificar_limites(self.tipo, self.pfac, self.afac, self.z)

    # ── Configuración ─────────────────────────────────────────────────────────
    @property
    def config(self) -> dict:
        """
        Diccionario con todos los parámetros de configuración de la hélice.

        Retorna
        -------
        dict con claves: tipo, pfac, afac, z y, según el tipo:
            re         (sólo SERIE_B)
            con_tobera (sólo Kaplan)
        """
        cfg = {
            'tipo': self.tipo,
            'pfac': self.pfac,
            'afac': self.afac,
            'z'   : self.z,
        }
        if self.tipo == 'SERIE_B':
            cfg['re'] = self.re
        if self.tipo in ('KAPLAN_KA470_19A', 'KAPLAN_KA575_19A'):
            cfg['con_tobera'] = self.con_tobera
        return cfg
