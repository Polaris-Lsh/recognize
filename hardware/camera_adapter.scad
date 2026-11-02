/*
Claire camera adapter: 19x19 bracket -> 32x32 UVC board.

Print: PLA/PETG, 3 perimeters, 30-40% infill, 0.2 mm layers.
Measure first, then adjust variables if your board/bracket differs.

Mounting:
- 4x M2 nylon standoffs (female-female) between board and plate.
- M2x6 screws through the board, standoffs, and plate; nylon washers.
- Attach plate to the 19x19 bracket using two M2 screws through the
  horizontal or vertical slots, or two small zip ties.
- Keep the lens center close to the tilt axis; add a small counterweight
  behind the camera if the head droops.
*/
$fn = 64;

plate_size = 50;       // square plate side, mm
thickness = 3;         // plate thickness, mm
corner_radius = 4;
lens_hole = 18;        // clear opening around the lens barrel
camera_hole_d = 2.3;   // M2 clearance
bracket_slot_w = 2.3;
bracket_slot_l = 26;

// Common 32x32 board hole spacings. Measure and keep the matching set.
camera_spacings = [24, 28, 32];
bracket_offset = 9.5;  // 19 mm / 2

module rounded_plate(size, h, r) {
    hull() {
        for (x = [-1, 1], y = [-1, 1])
            translate([x * (size / 2 - r), y * (size / 2 - r), 0])
                cylinder(r = r, h = h, center = true);
    }
}

difference() {
    rounded_plate(plate_size, thickness, corner_radius);

    // Lens opening.
    translate([0, 0, -thickness])
        cylinder(d = lens_hole, h = thickness * 3);

    // Four-hole patterns for common camera boards.
    for (spacing = camera_spacings)
        for (sx = [-1, 1], sy = [-1, 1])
            translate([sx * spacing / 2, sy * spacing / 2, -thickness])
                cylinder(d = camera_hole_d, h = thickness * 3);

    // Bracket slots: horizontal and vertical options for 19 mm mounts.
    for (y = [-1, 1])
        translate([0, y * bracket_offset, -thickness])
            cube([bracket_slot_l, bracket_slot_w, thickness * 3], center = true);
    for (x = [-1, 1])
        translate([x * bracket_offset, 0, -thickness])
            cube([bracket_slot_w, bracket_slot_l, thickness * 3], center = true);

    // Corner tie-down holes for zip ties or spare M2 screws.
    for (x = [-1, 1], y = [-1, 1])
        translate([x * 20, y * 20, -thickness])
            cylinder(d = 2.3, h = thickness * 3);

    // Zip-tie slots: no screws needed for the first prototype.
    for (x = [-1, 1])
        translate([x * 20, 0, -thickness])
            cube([3, 12, thickness * 3], center = true);
    for (y = [-1, 1])
        translate([0, y * 20, -thickness])
            cube([12, 3, thickness * 3], center = true);
}
