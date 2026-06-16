import numpy as np

"""
    Ez a függvény azt csinálja, hogy a pontfelhő sűrűségétől függetlenül ugyanazt a “fizikai méretű” környezetet vizsgálod.
    Azért kell, mert a pontfelhők nem uniform sűrűségüek, skálájuk változó.
    Valamint a különböző szenzorok is különböző pont távolságokat adnak.
    ISS-ben ez a radius haztározza meg, hogy
        milyen lokális környezetet vizsgálunk
        A kovariancia mátrix mit lát
        A sajátértékek mennyire stabilak
    """

@staticmethod
def adaptive_radius(pcd, num):
    # Minden pontra kiszámolja, hogy mekkora a legközelebbi szomszédja távolságban
    distances = pcd.compute_nearest_neighbor_distance()

    # Lokális sűrűségmérő
    # ha kicsi érték, akkor sűrű a pontfelhő
    resolution = np.mean(distances)

    # Felskálázzuk egy a felhasználó által adott számmal
    radius = num * resolution

    return radius