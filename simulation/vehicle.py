import carla
import time
import math

# Connexion au serveur CARLA
client = carla.Client("localhost", 2000)
client.set_timeout(20.0)

world = client.get_world()
blueprints = world.get_blueprint_library()

vehicle = None

try:
    # Selection du vehicule
    vehicle_bp = blueprints.find("vehicle.tesla.model3")
    vehicle_bp.set_attribute("role_name", "ego")

    # Creation du vehicule
    spawn_points = world.get_map().get_spawn_points()

    for point in spawn_points:
        vehicle = world.try_spawn_actor(vehicle_bp, point)

        if vehicle is not None:
            break

    if vehicle is None:
        raise RuntimeError("Impossible de creer le vehicule")

    # Activation du pilotage automatique
    vehicle.set_autopilot(True)

    print("Vehicule cree :", vehicle.id)
    print("Pilotage automatique active")

    spectator = world.get_spectator()

    while True:
        transform = vehicle.get_transform()
        velocity = vehicle.get_velocity()

        speed = 3.6 * math.sqrt(
            velocity.x**2 +
            velocity.y**2 +
            velocity.z**2
        )

        # Camera de suivi du vehicule
        spectator.set_transform(
            carla.Transform(
                transform.location + carla.Location(z=20),
                carla.Rotation(pitch=-90)
            )
        )

        print(
            f"Position X: {transform.location.x:.2f} | "
            f"Position Y: {transform.location.y:.2f} | "
            f"Vitesse: {speed:.2f} km/h"
        )

        time.sleep(0.5)

except KeyboardInterrupt:
    print("Arret de la simulation")

finally:
    if vehicle is not None:
        vehicle.destroy()
        print("Vehicule supprime")