/*
Claire pan-only servo base (SG90 / MG90S).

Why pan-only: the 11/12 world-lock demo needs left-right head motion.
A fixed tilt removes one servo, one linkage, and a lot of cable/backlash risk.

Print:
- base: PLA/PETG, 0.2 mm layers, 3 walls, 30-40% infill, no supports.
- horn_plate: same, print flat.

Assembly:
1. Insert servo from below into the top opening; its two tabs rest under the top plate.
2. M2 screws through the two top holes, through the servo tabs, with M2 nuts below.
3. Press the servo horn on the shaft; screw the round horn plate to the horn
   with the center screw plus 2 small screws through the outer slots.
4. Screw the 32x32 camera adapter to the horn plate's four M2 holes.
5. Keep the camera lens near the pan axis; add a small counterweight if needed.

Measure the actual servo before printing:
- body 22.8 x 12.2 x 22.5 mm (typical SG90/MG90S)
- tab overall length about 32.5 mm, hole spacing about 28 mm
If yours differs, edit servo_* variables.
*/
$fn = 64;

// "both" for preview, "base" / "horn" for separate STL export.
part = "both";

// Servo body and mounting tabs
servo_body_x = 23.0;
servo_body_y = 12.4;
servo_body_z = 22.5;
servo_tab_hole_x = 28.0;   // nominal center-to-center; slot below tolerates 16-40 mm
servo_tab_hole_d = 2.3;
servo_tab_slot_length = 12.0;

// Base
plate_x = 80;
plate_y = 60;
plate_t = 5;
leg_h = 32;
leg_size = 9;
leg_x = 33;
leg_y = 23;
base_screw_d = 3.2;

// Camera horn plate
horn_plate_d = 50;
horn_plate_t = 4;
camera_hole_spacing = 28;  // common 32x32 board; edit if measured differently
camera_hole_d = 2.3;

module rounded_box(x, y, z, r) {
    hull() {
        for (sx = [-1, 1], sy = [-1, 1])
            translate([sx * (x / 2 - r), sy * (y / 2 - r), 0])
                cylinder(r = r, h = z, center = true);
    }
}

module pan_base() {
    // Four legs (overlap 2 mm into the top plate so the STL is one solid)
    for (sx = [-1, 1], sy = [-1, 1])
        translate([sx * leg_x, sy * leg_y, (leg_h + 2) / 2])
            cylinder(d = leg_size, h = leg_h + 2, center = true);

    // Top plate
    translate([0, 0, leg_h + plate_t / 2])
        rounded_box(plate_x, plate_y, plate_t, 4);

    // Servo opening, through the top plate
    translate([0, 0, leg_h + plate_t / 2])
        cube([servo_body_x + 1.0, servo_body_y + 1.0, plate_t + 2], center = true);

    // Slotted M2 clearance for unknown servo tab spacing.
    // Nominal 28 mm spacing; slot accepts roughly 16-40 mm center distance.
    for (sx = [-1, 1])
        translate([sx * servo_tab_hole_x / 2, 0, leg_h + plate_t / 2])
            cube([servo_tab_slot_length, servo_tab_hole_d, plate_t + 2], center = true);

    // Four base mounting holes (optional desk screws / rubber feet)
    for (sx = [-1, 1], sy = [-1, 1])
        translate([sx * 35, sy * 25, leg_h + plate_t / 2])
            cylinder(d = base_screw_d, h = plate_t + 2, center = true);
}

module horn_plate() {
    difference() {
        cylinder(d = horn_plate_d, h = horn_plate_t, center = true);

        // Center screw / servo shaft clearance
        cylinder(d = 2.3, h = horn_plate_t + 2, center = true);

        // Four camera-board holes (28 mm spacing by default)
        for (sx = [-1, 1], sy = [-1, 1])
            translate([sx * camera_hole_spacing / 2,
                       sy * camera_hole_spacing / 2, 0])
                cylinder(d = camera_hole_d, h = horn_plate_t + 2, center = true);

        // Four radial slots for the supplied servo horn arms
        for (a = [0, 90, 180, 270])
            rotate([0, 0, a])
                translate([15, 0, 0])
                    hull() {
                        translate([-5, 0, 0]) cylinder(d = 2.3, h = horn_plate_t + 2, center = true);
                        translate([5, 0, 0]) cylinder(d = 2.3, h = horn_plate_t + 2, center = true);
                    }
    }
}

// Render selected part. Export via:
//   openscad -D part=\"base\" -o pan_base.stl pan_base.scad
//   openscad -D part=\"horn\" -o pan_horn.stl pan_base.scad
if (part == "base") {
    pan_base();
} else if (part == "horn") {
    horn_plate();
} else {
    pan_base();
    translate([0, 80, horn_plate_t / 2]) horn_plate();
}
