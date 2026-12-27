"""Place image planes in a centered Blender scene with Parallax's axis directions."""
from __future__ import annotations

import re

import bpy
from mathutils import Matrix, Quaternion, Vector

from web.field.field_model import FieldModel


def _number(obj):
    match = re.search(r"(\d+)(?:\.(\d+))?$", obj.name)
    return (int(match[1]), int(match[2] or 0)) if match else (0, 0)


def _by_id(objects, field):
    # The original Manta scene uses Mesh_211..242 for IDs 1..32. Other
    # scenes must identify each texture explicitly, including nonconsecutive IDs.
    if field.season == "2026-rebuilt-welded" and all("tag_id" not in o for o in objects):
        return dict(enumerate(sorted(objects, key=_number), start=1))
    if any("tag_id" not in o for o in objects):
        raise ValueError("Set the tag_id custom property on every AprilTag face and backing plate")
    result = {int(o["tag_id"]): o for o in objects}
    if len(result) != len(objects):
        raise ValueError("Duplicate AprilTag mesh IDs")
    return result


def place_apriltags(field: FieldModel, scene=None):
    """Return the placed faces indexed by ID. Local -Y faces out, +X right, +Z up."""
    scene = scene or bpy.context.scene
    parent = scene.objects.get("apriltags")
    if parent is None:
        raise ValueError("Missing 'apriltags' parent in the active Blender scene")
    kids = [o for o in scene.objects if o.parent == parent and o.type == "MESH"]

    def has_image(o):
        m = o.material_slots[0].material if o.material_slots else None
        return bool(m and m.node_tree and any(n.type == "TEX_IMAGE" and n.image for n in m.node_tree.nodes))

    faces = _by_id([o for o in kids if has_image(o)], field)
    plates = _by_id([o for o in kids if not has_image(o)], field)
    if faces.keys() != field.tags.keys() or not plates.keys() <= faces.keys():
        raise ValueError(f"AprilTag mesh IDs differ from {field.season}: "
                         f"missing {sorted(field.tags.keys() - faces.keys())}, "
                         f"unexpected {sorted((faces.keys() | plates.keys()) - field.tags.keys())}")

    shift = Vector((field.length_m / 2, field.width_m / 2, 0))
    for tid, face in faces.items():
        rotation = Quaternion(field.tag_quaternion(tid)).to_matrix()
        normal, right, up = rotation.col
        axes = Matrix((right, -normal, up)).transposed().to_4x4()
        centre = Vector(field.tag_translation(tid)) - shift
        face.matrix_world = Matrix.Translation(centre + normal * 0.0005) @ axes
        if tid in plates:
            plates[tid].matrix_world = Matrix.Translation(centre - normal * 0.0031) @ axes

    # Printed stock is matte. Keep the image texture and suppress specular glints.
    for obj in kids:
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or not mat.node_tree:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    for name in ("Roughness", "Specular IOR Level", "Metallic", "Coat Weight", "Sheen Weight"):
                        if name in node.inputs and not node.inputs[name].is_linked:
                            node.inputs[name].default_value = float(name == "Roughness")
    return faces
