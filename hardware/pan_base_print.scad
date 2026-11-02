// Print-oriented wrapper: top plate on the bed, four legs pointing up.
// Export: openscad -o pan_base_print.stl pan_base_print.scad
use <pan_base.scad>

translate([0, 0, 37])
    rotate([180, 0, 0])
        pan_base();
