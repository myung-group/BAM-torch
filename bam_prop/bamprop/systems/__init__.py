def get_system(name):
    if name == "aluminum":
        from .aluminum import AluminumSystem
        return AluminumSystem
    if name == "polymer":
        from .polymer import PolymerSystem
        return PolymerSystem
    if name == "quinone":
        from .quinone import QuinoneSystem
        return QuinoneSystem
    if name == "electrolyte":
        from .electrolyte import ElectrolyteSystem
        return ElectrolyteSystem
    raise KeyError(name)
