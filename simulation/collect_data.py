import carla
import csv
import math
import queue
from pathlib import Path

# Configuration
DURATION = 120
DELTA = 0.1

# Connexion CARLA
client = carla.Client("localhost", 2000)
client.set_timeout(20.0)

world = client.get_world()
blueprints = world.get_blueprint_library()
traffic_manager = client.get_trafficmanager(8000)

actors = []
original_settings = world.get_settings()
gps_queue = queue.Queue()
imu_queue = queue.Queue()

# Dossier du dataset
dataset_dir = Path(__file__).resolve().parent.parent / "datasets"
dataset_dir.mkdir(exist_ok=True)

csv_path = dataset_dir / "normal.csv"


def get_sensor_data(sensor_queue, frame):
    while True:
        data = sensor_queue.get(timeout=10)

        if data.frame == frame:
            return data

        if data.frame > frame:
            raise RuntimeError("Erreur de synchronisation")


try:
    # Mode synchrone
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DELTA

    world.apply_settings(settings)
    traffic_manager.set_synchronous_mode(True)

    # Creation du vehicule
    vehicle_bp = blueprints.find("vehicle.tesla.model3")
    vehicle_bp.set_attribute("role_name", "ego")

    vehicle = None

    for point in world.get_map().get_spawn_points():
        vehicle = world.try_spawn_actor(vehicle_bp, point)

        if vehicle is not None:
            break

    if vehicle is None:
        raise RuntimeError("Impossible de creer le vehicule")

    actors.append(vehicle)
    vehicle.set_autopilot(True, 8000)

    print("[OK] Vehicule cree")

    # Installation GPS
    gps_bp = blueprints.find("sensor.other.gnss")
    gps_bp.set_attribute("sensor_tick", "0.0")

    gps = world.spawn_actor(
        gps_bp,
        carla.Transform(),
        attach_to=vehicle
    )

    actors.append(gps)
    gps.listen(gps_queue.put)

    print("[OK] GPS installe")

    # Installation IMU
    imu_bp = blueprints.find("sensor.other.imu")
    imu_bp.set_attribute("sensor_tick", "0.0")

    imu = world.spawn_actor(
        imu_bp,
        carla.Transform(),
        attach_to=vehicle
    )

    actors.append(imu)
    imu.listen(imu_queue.put)

    print("[OK] IMU installee")

    spectator = world.get_spectator()

    # Creation du fichier CSV
    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "timestamp",
            "frame",
            "gps_lat",
            "gps_lon",
            "gps_alt",
            "accel_x",
            "accel_y",
            "accel_z",
            "gyro_x",
            "gyro_y",
            "gyro_z",
            "compass",
            "speed_kmh",
            "ground_truth_x",
            "ground_truth_y",
            "ground_truth_z",
            "attack_label"
        ])

        print("[INFO] Collecte des donnees normales")

        for step in range(int(DURATION / DELTA)):

            frame = world.tick()

            gps_data = get_sensor_data(gps_queue, frame)
            imu_data = get_sensor_data(imu_queue, frame)

            transform = vehicle.get_transform()
            velocity = vehicle.get_velocity()

            speed = 3.6 * math.sqrt(
                velocity.x**2 +
                velocity.y**2 +
                velocity.z**2
            )

            location = transform.location

            writer.writerow([
                gps_data.timestamp,
                frame,
                gps_data.latitude,
                gps_data.longitude,
                gps_data.altitude,
                imu_data.accelerometer.x,
                imu_data.accelerometer.y,
                imu_data.accelerometer.z,
                imu_data.gyroscope.x,
                imu_data.gyroscope.y,
                imu_data.gyroscope.z,
                imu_data.compass,
                speed,
                location.x,
                location.y,
                location.z,
                0
            ])

            # Suivi du vehicule
            spectator.set_transform(
                carla.Transform(
                    location + carla.Location(z=20),
                    carla.Rotation(pitch=-90)
                )
            )

            if step % 10 == 0:
                file.flush()

                print(
                    f"[{step * DELTA:.1f}s] "
                    f"GPS: {gps_data.latitude:.7f}, "
                    f"{gps_data.longitude:.7f} | "
                    f"Vitesse: {speed:.2f} km/h | "
                    f"Accel X: "
                    f"{imu_data.accelerometer.x:.2f}"
                )

    print("[OK] Collecte terminee")
    print("[OK] Dataset :", csv_path)

except KeyboardInterrupt:
    print("[INFO] Arret manuel")

finally:
    for actor in reversed(actors):
        if isinstance(actor, carla.Sensor):
            actor.stop()

        actor.destroy()

    traffic_manager.set_synchronous_mode(False)
    world.apply_settings(original_settings)

    print("[OK] Nettoyage termine")