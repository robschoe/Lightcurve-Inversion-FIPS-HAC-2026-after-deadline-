import numpy as np

def angle_to_mode(angle):
    """Return the elevation in degrees of the top and bottom cameras for an illumination angle, as described by the challenge."""
    match angle:
        case 0:
            return 21
        case 45 | 135:
            return 26
        case 90:
            return 26
        case 225 | 270:
            return 24
        case 315:
            return 24

def create_camera(name, angle, mode):
    """Return the position of a camera at distance 20 for an illumination angle; mode 0 = middle, 1 = top, -1 = bottom."""

    r=20
    anglexy=np.deg2rad(angle+180)
    anglez=np.deg2rad(90-angle_to_mode(angle)*mode)
    x=r*np.cos(anglexy)*np.sin(anglez)
    y=r*np.sin(anglexy)*np.sin(anglez)
    z=r*np.cos(anglez)

    pos = np.array([x, y, z], dtype=np.float32)
    
    return pos
