from math import isfinite
from enum import Enum


class ParticleType(str, Enum):
    """Enumeration of particle types in the chemistry module."""

    ATOM = "atom"
    NUCLEUS = "nucleus"
    ELECTRON = "electron"
    LONE_PAIR = "lone_pair"
    BOND = "bond"


class ChemGlobals:
    """A class to hold global variables for the chemistry module."""

    # Die Größe der Elektronenwolke um den Kern. Kleinere Werte = kleinere Elektronenbahnen.
    # 0.055 entspricht etwa 0.55 Å, was eine typische Größe für die Elektronenwolke eines Atoms ist.
    ELECTRON_DISPLAY_RADIUS = 0.055

    # Die Stärke der Kernabstoßung bei Kernabstand 0.0. 1.0 bedeutet keine Abstoßung, 5.0 bedeutet 5-fache Abstoßung.
    NUCLEUS_REPULSION_FACTOR = 1.0

    # gebundene Elektronenpaare werden in einem 'zylinder' gebunden, dessen Laenge geregelt wird.
    # Abstoßung und ANziehung wird neben Coulomb auch durch 'Feder'-Weg reguliert.
    BOND_MINIMUM_LENGTH = 0.22

    # Der Abstand, bei dem die Kernabstoßung für gebundene Atompaare auf 10 % des Exzesses über Faktor 1 abgeklungen ist.
    BONDED_NUCLEUS_REPULSION_RADIUS = 1.0

    # Geschwindigkeitserhalt pro Referenzintervall: kleiner = mehr Dämpfung,
    # größer = längere Bewegung; 1.0 bedeutet keine Dämpfung.
    DAMPING_FACTOR = 0.9
    # Zeitspanne, über die DAMPING_FACTOR angewendet wird (1/60 s = 60 FPS).
    # DAMPING_REFERENCE_DT = 1 / 60
    DAMPING_REFERENCE_DT = 1 / 20
    # Dauer eines Physik-Teilschritts: kleiner = genauer/stabiler, aber rechenintensiver;
    # größer = schnellere, aber gröbere und potenziell instabilere Bewegung.
    # SIMULATION_DT = 1 / 240
    SIMULATION_DT = 1 / 20
    # Anzahl Physik-Teilschritte pro Bild: größer = mehr Simulation pro Bild
    # und höhere Rechenlast. Zusammen mit SIMULATION_DT bestimmt dies die Simulationszeit pro Bild.
    SIMULATION_STEPS_PER_FRAME = 4
    # Standardabweichung eines zufälligen Geschwindigkeitsstoßes pro Raumachse
    # und DAMPING_REFERENCE_DT. Kleiner = ruhigere Bewegung, größer = stärkere
    # Brownsche Bewegung. 0.0 deaktiviert die zufälligen Stöße.
    # BROWNIAN_VELOCITY_AMPLITUDE = 0.02
    BROWNIAN_VELOCITY_AMPLITUDE = 0.0015
    # Separater Faktor für die Brownsche Geschwindigkeitsstreuung der Elektronen
    # in freien Elektronenpaaren.
    LONE_PAIR_BROWNIAN_VELOCITY_FACTOR = 2.5
    # Radius der sichtbaren Lone-Pair-Elektronen relativ zum Elektronenbahnradius.
    LONE_PAIR_VISUAL_RADIUS_FACTOR = 0.35
    # Anzahl der zuletzt gespeicherten Kernpositionen je Atom. Bei 60 Bildern/s
    # entsprechen 1000 Punkte etwa 16,7 Sekunden.
    TRACE_POINT_LIMIT = 1000
    # Markiere die Kernposition einmal pro simulierter Sekunde mit einem Kreuz.
    TRACE_MARKER_INTERVAL_SECONDS = 1.0

    PLACEMENT_RADIUS_FACTOR = 3.0
    PLACEMENT_SEARCH_LIMIT = 256
    PLACEMENT_SEARCH_TOLERANCE = 1e-5

    @classmethod
    def apply(cls, options):
        """Wendet die Optionen auf die globalen Variablen an."""

        def overwrite_if_not_none(attr_name):
            if hasattr(options, attr_name):
                value = getattr(options, attr_name)
                if value is not None:
                    setattr(cls, attr_name, value)

        for var_name in vars(cls).keys():
            overwrite_if_not_none(var_name)

        if cls.BROWNIAN_VELOCITY_AMPLITUDE < 0:
            raise ValueError("Die Brownsche Bewegungsamplitude darf nicht negativ sein")
        if cls.DAMPING_REFERENCE_DT <= 0:
            raise ValueError("Das Dämpfungs-Referenzintervall muss positiv sein")

        if not isfinite(cls.LONE_PAIR_VISUAL_RADIUS_FACTOR) or cls.LONE_PAIR_VISUAL_RADIUS_FACTOR < 0:
            raise ValueError("LONE_PAIR_VISUAL_RADIUS_FACTOR muss endlich und nicht negativ sein")

        if not isfinite(cls.PLACEMENT_RADIUS_FACTOR) or cls.PLACEMENT_RADIUS_FACTOR < 0:
            raise ValueError("PLACEMENT_RADIUS_FACTOR muss endlich und nicht negativ sein")

        if cls.TRACE_POINT_LIMIT < 2:
            raise ValueError("TRACE_POINT_LIMIT muss mindestens 2 sein")
        if cls.TRACE_MARKER_INTERVAL_SECONDS <= 0:
            raise ValueError("Das Trace-Marker-Intervall muss positiv sein")
