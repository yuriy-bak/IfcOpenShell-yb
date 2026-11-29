# Bonsai - OpenBIM Blender Add-on
# Copyright (C) 2020, 2021 Dion Moult <dion@thinkmoult.com>
#
# This file is part of Bonsai.
#
# Bonsai is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Bonsai is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Bonsai.  If not, see <http://www.gnu.org/licenses/>.

import copy
from math import atan2, degrees, pi, radians
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Optional, Union

import bpy
import ifcopenshell
import ifcopenshell.api.geometry
import ifcopenshell.api.pset
import ifcopenshell.api.type
import ifcopenshell.util.element
import ifcopenshell.util.placement
import ifcopenshell.util.representation
import ifcopenshell.util.type
import ifcopenshell.util.unit
import mathutils.geometry
from mathutils import Matrix, Vector

import bonsai.core.geometry
import bonsai.core.material
import bonsai.core.root
import bonsai.tool as tool
from bonsai.bim.ifc import IfcStore
from bonsai.bim.module.model.decorator import (
    PolylineDecorator,
    ProductDecorator,
    ProfileDecorator,
)
from bonsai.bim.module.model.polyline import PolylineOperator

ProfileFrom2PointsReturn = Union[dict[str, Any], None]
COLLINEAR_TOLERANCE = 0.99999  # Cosine of about 0.26 degrees.


class DumbProfileGenerator:
    def __init__(self, relating_type: ifcopenshell.entity_instance):
        self.relating_type = relating_type
        self.unit_scale = ifcopenshell.util.unit.calculate_unit_scale(tool.Ifc.get())

    def generate(
        self,
        insertion_type: Literal["CURSOR", "POLYLINE"] = "CURSOR",
        polyline_points: Optional[list[Vector]] = None,
    ) -> Union[tuple[list[ProfileFrom2PointsReturn], bool], bpy.types.Object, None]:
        """:param polyline_points: World coordinates for the ``POLYLINE`` insertion type.
        If not provided, the points drawn with the polyline tool are used.
        """
        self.insertion_type = insertion_type
        self.polyline_points = polyline_points
        self.file = tool.Ifc.get()
        self.unit_scale = ifcopenshell.util.unit.calculate_unit_scale(tool.Ifc.get())
        material = ifcopenshell.util.element.get_material(self.relating_type)
        if material and material.is_a("IfcMaterialProfileSet"):
            self.profile_set = material
        else:
            return

        self.body_context = ifcopenshell.util.representation.get_context(tool.Ifc.get(), "Model", "Body", "MODEL_VIEW")
        self.axis_context = ifcopenshell.util.representation.get_context(tool.Ifc.get(), "Model", "Axis", "GRAPH_VIEW")
        props = tool.Model.get_model_props()

        self.container = None
        self.container_obj = None
        if container := tool.Root.get_default_container():
            self.container = container
            self.container_obj = tool.Ifc.get_object(container)

        self.depth = props.extrusion_depth
        self.rotation = 0
        self.location = Vector((0, 0, 0))
        self.cardinal_point = int(props.cardinal_point)
        if self.insertion_type == "POLYLINE":
            return self.derive_from_polyline()
        elif self.insertion_type == "CURSOR":
            return self.derive_from_cursor()

    def derive_from_polyline(self) -> tuple[list[ProfileFrom2PointsReturn], bool]:
        if self.polyline_points is not None:
            polyline_points = [Vector(p) for p in self.polyline_points]
        else:
            polyline_props = tool.Model.get_polyline_props()
            polyline_data = polyline_props.insertion_polyline
            points = polyline_data[0].polyline_points if polyline_data else []
            polyline_points = [Vector((p.x, p.y, p.z)) for p in points]
        is_polyline_closed = False
        if len(polyline_points) > 3:
            if polyline_points[0] == polyline_points[-1]:
                is_polyline_closed = True

        profiles: list[ProfileFrom2PointsReturn] = []
        for vec1, vec2 in zip(polyline_points[:-1], polyline_points[1:]):
            coords = (vec1, vec2)
            if profile := self.create_profile_from_2_points(coords):
                profiles.append(profile)
        return profiles, is_polyline_closed

    def derive_from_cursor(self) -> bpy.types.Object:
        assert bpy.context.scene
        self.location = bpy.context.scene.cursor.location
        return self.create_profile()

    def create_profile(self) -> bpy.types.Object:
        ifc_class = ifcopenshell.util.type.get_applicable_entities(self.relating_type.is_a(), self.file.schema)[
            0
        ].ifc_class

        mesh = bpy.data.meshes.new("Dummy")
        obj = bpy.data.objects.new(tool.Model.generate_occurrence_name(self.relating_type, ifc_class), mesh)

        matrix_world = Matrix()
        if self.relating_type.is_a() not in ("IfcColumnType", "IfcPileType"):
            if self.insertion_type != "POLYLINE":
                matrix_world = Matrix.Rotation(pi / 2, 4, "Z") @ Matrix.Rotation(pi / 2, 4, "X") @ matrix_world
                matrix_world = Matrix.Rotation(self.rotation, 4, "Z") @ matrix_world
            else:
                rotation_matrix = self.direction.to_track_quat("Z", "Y")
                matrix_world = rotation_matrix.to_matrix().to_4x4() @ matrix_world

        matrix_world.translation = self.location
        if self.insertion_type != "POLYLINE" and self.container_obj:
            matrix_world.translation.z = self.container_obj.location.z
        element = bonsai.core.root.assign_class(
            tool.Ifc,
            tool.Collector,
            tool.Root,
            obj=obj,
            ifc_class=ifc_class,
            should_add_representation=False,
        )
        ifcopenshell.api.type.assign_type(self.file, related_objects=[element], relating_type=self.relating_type)

        material = ifcopenshell.util.element.get_material(element)
        material.CardinalPoint = self.cardinal_point

        obj.matrix_world = matrix_world
        bpy.context.view_layer.update()
        bonsai.core.geometry.edit_object_placement(tool.Ifc, tool.Geometry, tool.Surveyor, obj=obj)

        if self.axis_context:
            representation = ifcopenshell.api.geometry.add_axis_representation(
                tool.Ifc.get(),
                context=self.axis_context,
                axis=[(0.0, 0.0, 0.0), (0.0, 0.0, self.depth)],
            )
            ifcopenshell.api.geometry.assign_representation(
                tool.Ifc.get(), product=element, representation=representation
            )

        representation = ifcopenshell.api.geometry.add_profile_representation(
            tool.Ifc.get(),
            context=self.body_context,
            profile=self.profile_set.CompositeProfile or self.profile_set.MaterialProfiles[0].Profile,
            cardinal_point=self.cardinal_point,
            depth=self.depth,
        )
        ifcopenshell.api.geometry.assign_representation(tool.Ifc.get(), product=element, representation=representation)
        bonsai.core.geometry.switch_representation(
            tool.Ifc,
            tool.Geometry,
            obj=obj,
            representation=representation,
        )

        pset = ifcopenshell.api.pset.add_pset(self.file, product=element, name="EPset_Parametric")
        ifcopenshell.api.pset.edit_pset(self.file, pset=pset, properties={"Engine": "Bonsai.DumbProfile"})

        tool.Blender.select_object(obj)

        return obj

    def create_profile_from_2_points(
        self, coords: tuple[Vector, Vector], should_round: bool = False
    ) -> ProfileFrom2PointsReturn:
        self.direction = coords[1] - coords[0]
        length = self.direction.length
        if round(length, 4) < 0.001:
            return
        data: dict[str, Any] = {"coords": coords}

        self.depth = length
        self.rotation = atan2(self.direction[1], self.direction[0])
        if should_round:
            # Round to nearest 50mm (yes, metric for now)
            self.length = 0.05 * round(length / 0.05)
            angle_snap = tool.Snap.get_angle_snap_value(bpy.context)
            nearest_degree = radians(angle_snap)
            self.rotation = nearest_degree * round(self.rotation / nearest_degree)
        self.location = coords[0]
        data["obj"] = self.create_profile()
        return data


def join_polyline_profiles(profiles: list[ProfileFrom2PointsReturn], is_polyline_closed: bool) -> None:
    """Join consecutive profiles created along a polyline and connect MEP segment ports."""
    if not profiles:
        return
    if is_polyline_closed:
        for profile1, profile2 in zip(profiles, profiles[1:] + [profiles[0]]):
            DumbProfileJoiner().join_V(profile2["obj"], profile1["obj"])
    else:
        if len(profiles) == 1:
            profile1 = profiles[0]
            element1 = tool.Ifc.get_entity(profile1["obj"])
            if element1.is_a("IfcFlowSegment") or element1.is_a("IfcFlowFitting"):
                # lazy import to avoid circular import errors
                from bonsai.bim.module.model.mep import MEPGenerator

                MEPGenerator().setup_ports(profile1["obj"])
        else:
            connect_IfcFlowSegments = tool.Ifc.get_entity(profiles[0]["obj"]).is_a("IfcFlowSegment")
            for profile1, profile2 in zip(profiles[:-1], profiles[1:]):
                DumbProfileJoiner().join_V(profile2["obj"], profile1["obj"])
                if connect_IfcFlowSegments:
                    bpy.ops.bim.mep_connect_elements(
                        obj1_guid=tool.Ifc.get_entity(profile1["obj"]).GlobalId,
                        obj2_guid=tool.Ifc.get_entity(profile2["obj"]).GlobalId,
                    )


def is_edge_path_object(obj: Optional[bpy.types.Object]) -> bool:
    """Whether the object is a non-IFC mesh whose edges can be used as a path for profiles."""
    return bool(obj and obj.type == "MESH" and obj.select_get() and not tool.Ifc.get_entity(obj) and obj.data.edges)


class EdgeChain(NamedTuple):
    points: list[Vector]
    """World coordinates. A closed chain repeats its first point."""
    junction_ends: tuple[bool, bool]
    """Whether the start / end point lies inside another chain that runs through it (a branch)."""


def get_mesh_edge_chains(obj: bpy.types.Object, selected_only: bool = False) -> list[EdgeChain]:
    """Split the mesh edges into chains.

    At a vertex with more than two edges, a chain goes straight through if one of the other edges
    continues it in the same direction, and the remaining edges start branch chains. Otherwise
    the chains end there. An open chain starts from its end with the lower vertex index, which
    follows the drawing order of an extruded path. Points on a straight line are merged.
    """
    mesh = obj.data
    matrix_world = obj.matrix_world
    coords = [matrix_world @ v.co for v in mesh.vertices]
    edges = [tuple(e.vertices) for e in mesh.edges if not selected_only or e.select]
    vertex_edges: dict[int, list[int]] = {}
    for i, (v1, v2) in enumerate(edges):
        vertex_edges.setdefault(v1, []).append(i)
        vertex_edges.setdefault(v2, []).append(i)

    used_edges: set[int] = set()

    def get_other_vertex(edge: int, vertex: int) -> int:
        v1, v2 = edges[edge]
        return v2 if v1 == vertex else v1

    def get_direction(v1: int, v2: int) -> Vector:
        return (coords[v2] - coords[v1]).normalized()

    def walk(vertex: int, edge: int) -> list[int]:
        chain = [vertex]
        while True:
            used_edges.add(edge)
            previous_vertex, vertex = vertex, get_other_vertex(edge, vertex)
            chain.append(vertex)
            next_edges = [e for e in vertex_edges[vertex] if e not in used_edges]
            if not next_edges:  # An end or a closed loop.
                return chain
            if len(vertex_edges[vertex]) == 2:
                edge = next_edges[0]
                continue
            direction = get_direction(previous_vertex, vertex)
            edge = max(next_edges, key=lambda e: direction.dot(get_direction(vertex, get_other_vertex(e, vertex))))
            if direction.dot(get_direction(vertex, get_other_vertex(edge, vertex))) < COLLINEAR_TOLERANCE:
                return chain

    chains: list[list[int]] = []
    # Ends first so straight chains run through junctions, then junctions for branches,
    # then whatever is left are closed loops.
    for is_start_vertex in (lambda d: d == 1, lambda d: d > 2, lambda d: True):
        for vertex in sorted(vertex_edges):
            if not is_start_vertex(len(vertex_edges[vertex])):
                continue
            for edge in vertex_edges[vertex]:
                if edge not in used_edges:
                    chain = walk(vertex, edge)
                    if chain[0] > chain[-1]:
                        chain.reverse()
                    chains.append(chain)

    inner_vertices = {v for chain in chains for v in chain[1:-1]}
    result: list[EdgeChain] = []
    for chain in chains:
        points = [coords[chain[0]]]
        for i in range(1, len(chain) - 1):
            to_next = coords[chain[i + 1]] - coords[chain[i]]
            if (coords[chain[i]] - points[-1]).normalized().dot(to_next.normalized()) < COLLINEAR_TOLERANCE:
                points.append(coords[chain[i]])
        points.append(coords[chain[-1]])
        is_closed = chain[0] == chain[-1]
        junction_ends = (
            not is_closed and chain[0] in inner_vertices,
            not is_closed and chain[-1] in inner_vertices,
        )
        result.append(EdgeChain(points, junction_ends))
    return result


class DumbProfileRegenerator:
    def regenerate_from_profile_def(self, profile: ifcopenshell.entity_instance) -> None:
        self.file = tool.Ifc.get()
        objs = []
        if not profile:
            return

        element_types = set()
        for element in self.get_elements_using_profile(profile):
            obj = tool.Ifc.get_object(element)
            if obj:
                objs.append(obj)
                if element.is_a("IfcElementType"):
                    element_types.add(element)

        DumbProfileRecalculator().recalculate(objs)

        # update related thumbnails
        for element in self.get_element_types_using_profile(profile):
            tool.Model.mark_thumbnail_for_update(element)

    def regenerate_from_profile(self, usecase_path: str, ifc_file: ifcopenshell.file, settings: dict[str, Any]) -> None:
        self.file = ifc_file
        objs = []
        profile = settings["profile"].Profile
        if not profile:
            return
        for element in self.get_elements_using_profile(profile):
            obj = tool.Ifc.get_object(element)
            if obj:
                objs.append(obj)
        DumbProfileRecalculator().recalculate(objs)

    def get_elements_using_profile(self, profile: ifcopenshell.entity_instance) -> list[ifcopenshell.entity_instance]:
        results = []
        profile_sets = [
            mp.ToMaterialProfileSet[0] for mp in self.file.get_inverse(profile) if mp.is_a("IfcMaterialProfile")
        ]
        for profile_set in profile_sets:
            for inverse in self.file.get_inverse(profile_set):
                if not inverse.is_a("IfcMaterialProfileSetUsage"):
                    continue
                if self.file.schema == "IFC2X3":
                    for rel in self.file.get_inverse(inverse):
                        if not rel.is_a("IfcRelAssociatesMaterial"):
                            continue
                        results.extend(rel.RelatedObjects)
                else:
                    for rel in inverse.AssociatedTo:
                        results.extend(rel.RelatedObjects)
        return [e for e in results if not e.is_a("IfcStructuralItem")]

    def get_element_types_using_profile(
        self, profile: ifcopenshell.entity_instance
    ) -> list[ifcopenshell.entity_instance]:
        results = []
        profile_sets = [
            mp.ToMaterialProfileSet[0] for mp in self.file.get_inverse(profile) if mp.is_a("IfcMaterialProfile")
        ]
        for profile_set in profile_sets:
            for inverse in self.file.get_inverse(profile_set):
                if not inverse.is_a("IfcRelAssociatesMaterial"):
                    continue
                results.extend(inverse.RelatedObjects)
        return results


class ExtendProfile(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.extend_profile"
    bl_label = "Extend Profile"
    bl_options = {"REGISTER", "UNDO"}
    join_type: bpy.props.EnumProperty(
        items=[("-", "Unjoin", ""), ("L", "L", ""), ("V", "V", ""), ("T", "T", "")],
        default="-",
    )

    if TYPE_CHECKING:
        join_type: Literal["-", "L", "V", "T"]

    def _execute(self, context):
        selected_objs = context.selected_objects
        joiner = DumbProfileJoiner()
        if self.join_type == "-":
            for obj in selected_objs:
                joiner.unjoin(obj)
            return {"FINISHED"}
        if not context.active_object:
            return {"FINISHED"}
        for obj in selected_objs:
            tool.Geometry.clear_scale(obj)

        if len(selected_objs) == 1:
            joiner.join_E(context.active_object, context.scene.cursor.location)
            return {"FINISHED"}

        if len(selected_objs) == 2:
            if self.join_type == "L":
                joiner.join_L(next(o for o in selected_objs if o != context.active_object), context.active_object)
            elif self.join_type == "V":
                joiner.join_V(next(o for o in selected_objs if o != context.active_object), context.active_object)
        if len(selected_objs) < 2:
            return {"FINISHED"}
        if self.join_type == "T":
            for obj in selected_objs:
                if obj == context.active_object:
                    continue
                joiner.join_T(obj, context.active_object)

        return {"FINISHED"}


class DumbProfileJoiner:
    def __init__(self):
        self.unit_scale = ifcopenshell.util.unit.calculate_unit_scale(tool.Ifc.get())
        self.axis_context = ifcopenshell.util.representation.get_context(tool.Ifc.get(), "Model", "Axis", "GRAPH_VIEW")
        self.body_context = ifcopenshell.util.representation.get_context(tool.Ifc.get(), "Model", "Body", "MODEL_VIEW")

    def unjoin(self, profile1: bpy.types.Object) -> None:
        element1 = tool.Ifc.get_entity(profile1)
        if not element1:
            return

        ifcopenshell.api.geometry.disconnect_path(tool.Ifc.get(), element=element1, connection_type="ATSTART")
        ifcopenshell.api.geometry.disconnect_path(tool.Ifc.get(), element=element1, connection_type="ATEND")

        axis1 = self.get_profile_axis(profile1)
        axis = copy.deepcopy(axis1)
        body = copy.deepcopy(axis1)
        self.recreate_profile(element1, profile1, axis, body)

    def join_E(self, profile1: bpy.types.Object, target: Vector, connection: Optional[str] = None) -> None:
        """`connection` = `ATEND` / `ATSTART` to explicitly define the reference point for the join.

        For example if profile 1m long and `target` is at (0, 0, 0.1) and `connection` = `None`
        it will implicitly use `connection` = `ATSTART` resulting in profile object 0.9m long and moved to (0, 0, 0.1).

        But with `connection` = `ATEND` it will result in the profile object 0.1m long, locaiton unchanged.
        """
        element1 = tool.Ifc.get_entity(profile1)
        if not element1:
            return
        axis1 = self.get_profile_axis(profile1)
        intersect, connection_value = mathutils.geometry.intersect_point_line(target, *axis1)
        if connection is None:
            connection = "ATEND" if connection_value > 0.5 else "ATSTART"

        ifcopenshell.api.geometry.disconnect_path(tool.Ifc.get(), element=element1, connection_type=connection)

        axis = copy.deepcopy(axis1)
        body = copy.deepcopy(axis1)
        axis[1 if connection == "ATEND" else 0] = intersect
        body[1 if connection == "ATEND" else 0] = intersect
        self.recreate_profile(element1, profile1, axis, body)

    def set_depth(self, profile1: bpy.types.Object, si_length: float) -> None:
        element1 = tool.Ifc.get_entity(profile1)
        if not element1:
            return

        ifcopenshell.api.geometry.disconnect_path(tool.Ifc.get(), element=element1, connection_type="ATEND")

        axis1 = self.get_profile_axis(profile1)
        axis = copy.deepcopy(axis1)
        body = copy.deepcopy(axis1)
        end = profile1.matrix_world @ Vector((0, 0, si_length))
        axis[1] = end
        body[1] = end
        self.recreate_profile(element1, profile1, axis, body)

    def join_T(self, profile1: bpy.types.Object, profile2: bpy.types.Object) -> None:
        element1 = tool.Ifc.get_entity(profile1)
        element2 = tool.Ifc.get_entity(profile2)
        axis1 = self.get_profile_axis(profile1)
        axis2 = self.get_profile_axis(profile2)
        intersect = tool.Cad.intersect_edges(axis1, axis2)
        if intersect:
            intersect, _ = intersect
        else:
            return
        connection = "ATEND" if tool.Cad.edge_percent(intersect, axis1) > 0.5 else "ATSTART"

        ifcopenshell.api.geometry.connect_path(
            tool.Ifc.get(),
            related_element=element1,
            relating_element=element2,
            relating_connection="ATPATH",
            related_connection=connection,
            description="BUTT",
        )

        self.recreate_profile(element1, profile1, axis1, axis1)

    def join_V(self, profile1: bpy.types.Object, profile2: bpy.types.Object) -> None:
        element1 = tool.Ifc.get_entity(profile1)
        element2 = tool.Ifc.get_entity(profile2)
        axis1 = self.get_profile_axis(profile1)
        axis2 = self.get_profile_axis(profile2)
        intersect = tool.Cad.intersect_edges(axis1, axis2)
        if intersect:
            intersect, _ = intersect
        else:
            return
        profile1_end = "ATEND" if tool.Cad.edge_percent(intersect, axis1) > 0.5 else "ATSTART"
        profile2_end = "ATEND" if tool.Cad.edge_percent(intersect, axis2) > 0.5 else "ATSTART"

        ifcopenshell.api.geometry.connect_path(
            tool.Ifc.get(),
            relating_element=element1,
            related_element=element2,
            relating_connection=profile1_end,
            related_connection=profile2_end,
            description="MITRE",
        )

        self.recreate_profile(element1, profile1, axis1, axis1)
        self.recreate_profile(element2, profile2, axis2, axis2)

    def join_L(self, profile1: bpy.types.Object, profile2: bpy.types.Object) -> None:
        element1 = tool.Ifc.get_entity(profile1)
        element2 = tool.Ifc.get_entity(profile2)
        axis1 = self.get_profile_axis(profile1)
        axis2 = self.get_profile_axis(profile2)
        intersect = tool.Cad.intersect_edges(axis1, axis2)
        if intersect:
            intersect, _ = intersect
        else:
            return
        profile1_end = "ATEND" if tool.Cad.edge_percent(intersect, axis1) > 0.5 else "ATSTART"
        profile2_end = "ATEND" if tool.Cad.edge_percent(intersect, axis2) > 0.5 else "ATSTART"

        ifcopenshell.api.geometry.connect_path(
            tool.Ifc.get(),
            relating_element=element1,
            related_element=element2,
            relating_connection=profile1_end,
            related_connection=profile2_end,
            description="BUTT",
        )

        self.recreate_profile(element1, profile1, axis1, axis1)
        self.recreate_profile(element2, profile2, axis2, axis2)

    def recreate_profile(self, element: ifcopenshell.entity_instance, obj: bpy.types.Object, axis=None, body=None):
        if not element or element.is_a("IfcStructuralItem"):
            return
        if axis is None or body is None:
            axis = body = self.get_profile_axis(obj)
        self.axis = copy.deepcopy(axis)
        self.body = copy.deepcopy(body)
        material = ifcopenshell.util.element.get_material(element, should_skip_usage=False)
        usage = None
        if not material:
            return
        if "ProfileSet" not in material.is_a():
            return
        if material.is_a("IfcMaterialProfileSetUsage"):
            usage = material
            material = material.ForProfileSet
        self.profile = material.CompositeProfile or material.MaterialProfiles[0].Profile
        self.clippings = []

        for rel in element.ConnectedTo:
            connection = rel.RelatingConnectionType
            other = tool.Ifc.get_object(rel.RelatedElement)
            if connection not in ["ATPATH", "NOTDEFINED"]:
                self.join(
                    obj, other, connection, rel.RelatedConnectionType, is_relating=True, description=rel.Description
                )
        for rel in element.ConnectedFrom:
            connection = rel.RelatedConnectionType
            other = tool.Ifc.get_object(rel.RelatingElement)
            if connection not in ["ATPATH", "NOTDEFINED"]:
                self.join(
                    obj, other, connection, rel.RelatingConnectionType, is_relating=False, description=rel.Description
                )

        new_matrix = copy.deepcopy(obj.matrix_world)
        new_matrix.translation = self.body[0].copy()
        new_matrix.invert()

        for clipping in self.clippings:
            if clipping["operand_type"] == "IfcHalfSpaceSolid":
                clipping["matrix"] = new_matrix @ clipping["matrix"]

        self.clippings.extend(tool.Model.get_manual_booleans(element))

        depth = (self.body[1] - self.body[0]).length

        if self.axis_context:
            axis = [(new_matrix @ a) for a in self.axis]
            new_axis = ifcopenshell.api.geometry.add_axis_representation(
                tool.Ifc.get(), context=self.axis_context, axis=axis
            )
            old_axis = ifcopenshell.util.representation.get_representation(element, "Model", "Axis", "GRAPH_VIEW")
            if old_axis:
                for inverse in tool.Ifc.get().get_inverse(old_axis):
                    ifcopenshell.util.element.replace_attribute(inverse, old_axis, new_axis)
                bonsai.core.geometry.remove_representation(tool.Ifc, tool.Geometry, obj=obj, representation=old_axis)
            else:
                ifcopenshell.api.geometry.assign_representation(
                    tool.Ifc.get(), product=element, representation=new_axis
                )

        def get_placement_axes(
            body_representation: Union[ifcopenshell.entity_instance, None],
        ) -> Union[tuple[tuple[float, float, float], tuple[float, float, float]], tuple[None, None]]:
            if not body_representation:
                return None, None
            extrusion = tool.Model.get_extrusion(body_representation)
            if not extrusion:
                return None, None
            position = extrusion.Position
            if position.Axis:
                return (position.Axis.DirectionRatios, position.RefDirection.DirectionRatios)
            return ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))

        old_body = ifcopenshell.util.representation.get_representation(element, "Model", "Body", "MODEL_VIEW")
        new_body = ifcopenshell.api.geometry.add_profile_representation(
            tool.Ifc.get(),
            context=self.body_context,
            profile=self.profile,
            depth=depth,
            cardinal_point=usage.CardinalPoint if usage else None,
            clippings=self.clippings,
            placement_zx_axes=get_placement_axes(old_body),
        )

        if old_body:
            for inverse in tool.Ifc.get().get_inverse(old_body):
                ifcopenshell.util.element.replace_attribute(inverse, old_body, new_body)
            assert isinstance(mesh := obj.data, bpy.types.Mesh)
            tool.Ifc.link(new_body, mesh)
            mesh.name = tool.Loader.get_mesh_name(new_body)
            bonsai.core.geometry.remove_representation(tool.Ifc, tool.Geometry, obj=obj, representation=old_body)
        else:
            ifcopenshell.api.geometry.assign_representation(tool.Ifc.get(), product=element, representation=new_body)

        previous_matrix = obj.matrix_world.copy()
        previous_origin = obj.location.copy()
        obj.location[0], obj.location[1], obj.location[2] = self.body[0]
        bpy.context.view_layer.update()
        if tool.Ifc.is_moved(obj):
            # Openings should move with the host overall ...
            # ... except their position should stay the same along the local Z axis of the wall
            for opening in [r.RelatedOpeningElement for r in element.HasOpenings]:
                percent = tool.Cad.edge_percent(self.body[0], (previous_origin, (previous_matrix @ Vector((0, 0, 1)))))
                is_z_offset_increased = True if percent < 0 else False

                change_in_z = (self.body[0] - previous_origin).length / self.unit_scale
                coordinates = list(opening.ObjectPlacement.RelativePlacement.Location.Coordinates)
                if is_z_offset_increased:
                    coordinates[2] += change_in_z
                else:
                    coordinates[2] -= change_in_z
                opening.ObjectPlacement.RelativePlacement.Location.Coordinates = coordinates
            bonsai.core.geometry.edit_object_placement(tool.Ifc, tool.Geometry, tool.Surveyor, obj=obj)
        bonsai.core.geometry.switch_representation(
            tool.Ifc,
            tool.Geometry,
            obj=obj,
            representation=new_body,
        )
        tool.Geometry.record_object_materials(obj)
        if element.is_a("IfcFlowSegment") or element.is_a("IfcFlowFitting"):
            # lazy import to avoid circular import errors
            from bonsai.bim.module.model.mep import MEPGenerator

            MEPGenerator().setup_ports(obj)

    def join(self, profile1, profile2, connection1, connection2, is_relating=True, description="BUTT"):
        element1 = tool.Ifc.get_entity(profile1)
        element2 = tool.Ifc.get_entity(profile2)
        axis1 = self.get_profile_axis(profile1)
        axis2 = self.get_profile_axis(profile2)

        angle = tool.Cad.angle_edges(axis1, axis2, signed=False, degrees=True)
        if tool.Cad.is_x(angle, (0, 180), tolerance=0.001):
            return False

        intersect, _ = tool.Cad.intersect_edges(axis1, axis2)

        proposed_axis = [self.axis[0], intersect] if connection1 == "ATEND" else [intersect, self.axis[1]]

        if tool.Cad.is_x(tool.Cad.angle_edges(self.axis, proposed_axis, degrees=True), 180):
            # The user has moved the element into an invalid position that cannot connect at the desired end
            return False

        self.axis[1 if connection1 == "ATEND" else 0] = intersect

        # Work out body extents

        if connection1 == "ATEND":
            axisl = (profile2.matrix_world.inverted() @ axis1[1]) - (profile2.matrix_world.inverted() @ axis1[0])
        elif connection1 == "ATSTART":
            axisl = (profile2.matrix_world.inverted() @ axis1[0]) - (profile2.matrix_world.inverted() @ axis1[1])
        else:
            assert False, connection1
        xy_angle = degrees(Vector((1, 0)).angle_signed(axisl.normalized().to_2d()))
        if xy_angle >= -135 and xy_angle <= -45:
            closest_plane = "bottom"
            furthest_plane = "top"
        elif xy_angle >= 45 and xy_angle <= 135:
            closest_plane = "top"
            furthest_plane = "bottom"
        elif xy_angle >= -45 and xy_angle <= 45:
            closest_plane = "left"
            furthest_plane = "right"
        else:
            closest_plane = "right"
            furthest_plane = "left"

        is_orthogonal = tool.Cad.is_x(tool.Cad.angle_edges(axis1, axis2, degrees=True), 90, tolerance=0.001)

        if description == "MITRE":
            # Mitre joints are an unofficial convention

            # Check the closest plane from the perspective of the other element
            if connection2 == "ATEND":
                axisl = (profile1.matrix_world.inverted() @ axis2[1]) - (profile1.matrix_world.inverted() @ axis2[0])
            elif connection2 == "ATSTART":
                axisl = (profile1.matrix_world.inverted() @ axis2[0]) - (profile1.matrix_world.inverted() @ axis2[1])
            else:
                assert False, connection2
            xy_angle2 = degrees(Vector((1, 0)).angle_signed(axisl.normalized().to_2d()))
            if xy_angle2 >= -135 and xy_angle2 <= -45:
                closest_plane2 = "bottom"
                furthest_plane2 = "top"
            elif xy_angle2 >= 45 and xy_angle2 <= 135:
                closest_plane2 = "top"
                furthest_plane2 = "bottom"
            elif xy_angle2 >= -45 and xy_angle2 <= 45:
                closest_plane2 = "left"
                furthest_plane2 = "right"
            else:
                closest_plane2 = "right"
                furthest_plane2 = "left"

            if connection1 == "ATEND":
                if tool.Cad.is_x(abs(xy_angle), (0, 90, 180), tolerance=0.001) and is_orthogonal:
                    plane = self.get_profile_plane(profile2, furthest_plane)
                    intersect = mathutils.geometry.intersect_line_plane(
                        axis1[0], axis1[1], plane.translation, plane.col[2].to_3d()
                    )
                    self.body[1] = intersect
                else:
                    plane = self.get_profile_plane(profile2, furthest_plane, z_inwards=False)
                    intersect = mathutils.geometry.intersect_line_plane(
                        axis1[0], axis1[1], plane.translation, plane.col[2].to_3d()
                    )
                    max_dim = self.get_max_bound_box_dimension(profile1)
                    self.body[1] = intersect + profile1.matrix_world.to_quaternion() @ Vector((0, 0, max_dim))

                # Mitre clip
                if connection1 == connection2:
                    plane1 = self.get_profile_plane(profile1, furthest_plane2)
                    plane2 = self.get_profile_plane(profile2, furthest_plane)
                    clip1, direction1 = mathutils.geometry.intersect_plane_plane(
                        plane1.translation, plane1.col[2].to_3d(), plane2.translation, plane2.col[2].to_3d()
                    )

                    plane1 = self.get_profile_plane(profile1, closest_plane2)
                    plane2 = self.get_profile_plane(profile2, closest_plane)
                    clip2, direction2 = mathutils.geometry.intersect_plane_plane(
                        plane1.translation, plane1.col[2].to_3d(), plane2.translation, plane2.col[2].to_3d()
                    )
                else:
                    plane1 = self.get_profile_plane(profile1, furthest_plane2)
                    plane2 = self.get_profile_plane(profile2, furthest_plane)
                    clip1, direction1 = mathutils.geometry.intersect_plane_plane(
                        plane1.translation, plane1.col[2].to_3d(), plane2.translation, plane2.col[2].to_3d()
                    )

                    plane1 = self.get_profile_plane(profile1, closest_plane2)
                    plane2 = self.get_profile_plane(profile2, closest_plane)
                    clip2, direction2 = mathutils.geometry.intersect_plane_plane(
                        plane1.translation, plane1.col[2].to_3d(), plane2.translation, plane2.col[2].to_3d()
                    )

                y_axis = direction2
                x_axis = (clip2 - clip1).normalized().to_3d()
                z_axis = x_axis.cross(y_axis)
                self.clippings.append(
                    {
                        "type": "IfcBooleanClippingResult",
                        "operand_type": "IfcHalfSpaceSolid",
                        "matrix": self.create_matrix(clip1, x_axis, y_axis, z_axis),
                    }
                )
            elif connection1 == "ATSTART":
                if tool.Cad.is_x(abs(xy_angle), (0, 90, 180), tolerance=0.001) and is_orthogonal:
                    plane = self.get_profile_plane(profile2, furthest_plane)
                    intersect = mathutils.geometry.intersect_line_plane(
                        axis1[0], axis1[1], plane.translation, plane.col[2].to_3d()
                    )
                    self.body[0] = intersect
                else:
                    plane = self.get_profile_plane(profile2, furthest_plane, z_inwards=False)
                    intersect = mathutils.geometry.intersect_line_plane(
                        axis1[0], axis1[1], plane.translation, plane.col[2].to_3d()
                    )
                    max_dim = self.get_max_bound_box_dimension(profile1)
                    self.body[0] = intersect - profile1.matrix_world.to_quaternion() @ Vector((0, 0, max_dim))

                if connection1 == connection2:
                    plane1 = self.get_profile_plane(profile1, furthest_plane2)
                    plane2 = self.get_profile_plane(profile2, furthest_plane)
                    clip1, direction1 = mathutils.geometry.intersect_plane_plane(
                        plane1.translation, plane1.col[2].to_3d(), plane2.translation, plane2.col[2].to_3d()
                    )

                    plane1 = self.get_profile_plane(profile1, closest_plane2)
                    plane2 = self.get_profile_plane(profile2, closest_plane)
                    clip2, direction2 = mathutils.geometry.intersect_plane_plane(
                        plane1.translation, plane1.col[2].to_3d(), plane2.translation, plane2.col[2].to_3d()
                    )
                else:
                    plane1 = self.get_profile_plane(profile1, furthest_plane2)
                    plane2 = self.get_profile_plane(profile2, furthest_plane)
                    clip1, direction1 = mathutils.geometry.intersect_plane_plane(
                        plane1.translation, plane1.col[2].to_3d(), plane2.translation, plane2.col[2].to_3d()
                    )

                    plane1 = self.get_profile_plane(profile1, closest_plane2)
                    plane2 = self.get_profile_plane(profile2, closest_plane)
                    clip2, direction2 = mathutils.geometry.intersect_plane_plane(
                        plane1.translation, plane1.col[2].to_3d(), plane2.translation, plane2.col[2].to_3d()
                    )

                y_axis = direction2
                x_axis = (clip2 - clip1).normalized().to_3d()
                z_axis = x_axis.cross(y_axis)
                self.clippings.append(
                    {
                        "type": "IfcBooleanClippingResult",
                        "operand_type": "IfcHalfSpaceSolid",
                        "matrix": self.create_matrix(clip1, x_axis, y_axis, z_axis),
                    }
                )
        else:
            # This is the standard L and T joints described by IFC
            if connection1 == "ATEND":
                if tool.Cad.is_x(abs(xy_angle), (0, 90, 180), tolerance=0.001) and is_orthogonal:
                    plane = self.get_profile_plane(profile2, furthest_plane if is_relating else closest_plane)
                    intersect = mathutils.geometry.intersect_line_plane(
                        axis1[0], axis1[1], plane.translation, plane.col[2].to_3d()
                    )
                    self.body[1] = intersect
                else:
                    plane = self.get_profile_plane(
                        profile2,
                        furthest_plane if is_relating else closest_plane,
                        z_inwards=False if is_relating else True,
                    )
                    intersect = mathutils.geometry.intersect_line_plane(
                        axis1[0], axis1[1], plane.translation, plane.col[2].to_3d()
                    )
                    max_dim = self.get_max_bound_box_dimension(profile1)
                    self.body[1] = intersect + profile1.matrix_world.to_quaternion() @ Vector((0, 0, max_dim))
                    self.clippings.append(
                        {
                            "type": "IfcBooleanClippingResult",
                            "operand_type": "IfcHalfSpaceSolid",
                            "matrix": plane,
                        }
                    )
            elif connection1 == "ATSTART":
                if tool.Cad.is_x(abs(xy_angle), (0, 90, 180), tolerance=0.001) and is_orthogonal:
                    plane = self.get_profile_plane(profile2, furthest_plane if is_relating else closest_plane)
                    intersect = mathutils.geometry.intersect_line_plane(
                        axis1[0], axis1[1], plane.translation, plane.col[2].to_3d()
                    )
                    self.body[0] = intersect
                else:
                    plane = self.get_profile_plane(
                        profile2,
                        furthest_plane if is_relating else closest_plane,
                        z_inwards=False if is_relating else True,
                    )
                    intersect = mathutils.geometry.intersect_line_plane(
                        axis1[0], axis1[1], plane.translation, plane.col[2].to_3d()
                    )
                    max_dim = self.get_max_bound_box_dimension(profile1)
                    self.body[0] = intersect - profile1.matrix_world.to_quaternion() @ Vector((0, 0, max_dim))
                    self.clippings.append(
                        {
                            "type": "IfcBooleanClippingResult",
                            "operand_type": "IfcHalfSpaceSolid",
                            "matrix": plane,
                        }
                    )

    def get_max_bound_box_dimension(self, obj):
        x = [v[0] for v in obj.bound_box]
        y = [v[1] for v in obj.bound_box]
        x_dim = max(x) - min(x)
        y_dim = max(y) - min(y)
        return x_dim if x_dim > y_dim else y_dim

    def get_profile_plane(self, obj, plane, z_inwards=True):
        # Get a matrix for one of the bounding planes of the profile to be used as cutting plane
        # Here's an example of looking at the end of an I-Beam profile with a +Z extrusion out of the screen
        #        top
        #      +-----+           Y
        #      |=====|           ^
        #      |  |  |           |
        # left |  |  | right     Z->X
        #      |  |  |
        #      |=====|
        #      +-----+
        #      bottom
        if plane == "top":
            max_y = max([v[1] for v in obj.bound_box])
            p = obj.matrix_world @ Vector((0, max_y, 0))
            x_axis = obj.matrix_world.to_quaternion() @ Vector((0, 0, 1))
            if z_inwards:
                y_axis = obj.matrix_world.to_quaternion() @ Vector((-1, 0, 0))
                z_axis = obj.matrix_world.to_quaternion() @ Vector((0, -1, 0))
            else:
                y_axis = obj.matrix_world.to_quaternion() @ Vector((1, 0, 0))
                z_axis = obj.matrix_world.to_quaternion() @ Vector((0, 1, 0))
        elif plane == "bottom":
            min_y = min([v[1] for v in obj.bound_box])
            p = obj.matrix_world @ Vector((0, min_y, 0))
            x_axis = obj.matrix_world.to_quaternion() @ Vector((0, 0, 1))
            if z_inwards:
                y_axis = obj.matrix_world.to_quaternion() @ Vector((1, 0, 0))
                z_axis = obj.matrix_world.to_quaternion() @ Vector((0, 1, 0))
            else:
                y_axis = obj.matrix_world.to_quaternion() @ Vector((-1, 0, 0))
                z_axis = obj.matrix_world.to_quaternion() @ Vector((0, -1, 0))
        elif plane == "right":
            max_x = max([v[0] for v in obj.bound_box])
            p = obj.matrix_world @ Vector((max_x, 0, 0))
            x_axis = obj.matrix_world.to_quaternion() @ Vector((0, 0, 1))
            if z_inwards:
                y_axis = obj.matrix_world.to_quaternion() @ Vector((0, 1, 0))
                z_axis = obj.matrix_world.to_quaternion() @ Vector((-1, 0, 0))
            else:
                y_axis = obj.matrix_world.to_quaternion() @ Vector((0, -1, 0))
                z_axis = obj.matrix_world.to_quaternion() @ Vector((1, 0, 0))
        elif plane == "left":
            min_x = min([v[0] for v in obj.bound_box])
            p = obj.matrix_world @ Vector((min_x, 0, 0))
            x_axis = obj.matrix_world.to_quaternion() @ Vector((0, 0, 1))
            if z_inwards:
                y_axis = obj.matrix_world.to_quaternion() @ Vector((0, -1, 0))
                z_axis = obj.matrix_world.to_quaternion() @ Vector((1, 0, 0))
            else:
                y_axis = obj.matrix_world.to_quaternion() @ Vector((0, 1, 0))
                z_axis = obj.matrix_world.to_quaternion() @ Vector((-1, 0, 0))
        else:
            assert False, plane
        return self.create_matrix(p, x_axis, y_axis, z_axis)

    def create_matrix(self, p: Vector, x: Vector, y: Vector, z: Vector) -> Matrix:
        return Matrix([x, y, z, p]).to_4x4().transposed()

    def get_profile_axis(self, obj: bpy.types.Object) -> list[Vector]:
        z_values = [v[2] for v in obj.bound_box]
        return [
            (obj.matrix_world @ Vector((0.0, 0.0, min(z_values)))),
            (obj.matrix_world @ Vector((0.0, 0.0, max(z_values)))),
        ]


class RecalculateProfile(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.recalculate_profile"
    bl_label = "Recalculate Profile"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.selected_objects

    def _execute(self, context):
        DumbProfileRecalculator().recalculate(context.selected_objects)
        return {"FINISHED"}


class DumbProfileRecalculator:
    def recalculate(self, profiles):
        "`profiles` is a list of blender profile objects"
        queue = set()

        # also recalculate all connected elements
        for profile in profiles:
            element = tool.Ifc.get_entity(profile)
            if not element or element.is_a("IfcStructuralItem"):
                continue
            queue.add((element, profile))
            connected_elements = []

            for rel in getattr(element, "ConnectedTo", []):
                connected_elements.append(rel.RelatedElement)
            for rel in getattr(element, "ConnectedFrom", []):
                connected_elements.append(rel.RelatingElement)

            for element in connected_elements:
                if element and not element.is_a("IfcStructuralItem"):
                    queue.add((element, tool.Ifc.get_object(element)))

        joiner = DumbProfileJoiner()
        for element, profile in queue:
            if profile:
                joiner.recreate_profile(element, profile)


class ChangeProfileDepth(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.change_profile_depth"
    bl_label = "Update"
    bl_description = "Update Profile Length"
    bl_options = {"REGISTER", "UNDO"}
    depth: bpy.props.FloatProperty(subtype="DISTANCE")

    @classmethod
    def poll(cls, context):
        return context.selected_objects

    def _execute(self, context):
        joiner = DumbProfileJoiner()
        for obj in context.selected_objects:
            joiner.set_depth(obj, self.depth)
        return {"FINISHED"}


class ChangeCardinalPoint(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.change_cardinal_point"
    bl_label = "Update"
    bl_description = "Update Cardinal Point for all selected objects."
    bl_options = {"REGISTER", "UNDO"}
    cardinal_point: bpy.props.IntProperty()

    @classmethod
    def poll(cls, context):
        return context.selected_objects

    def _execute(self, context):
        objs = []
        for obj in context.selected_objects:
            element = tool.Ifc.get_entity(obj)
            if not element:
                continue
            material = ifcopenshell.util.element.get_material(element, should_skip_usage=False)
            if not material:
                continue
            if material.is_a("IfcMaterialProfileSetUsage"):
                material.CardinalPoint = self.cardinal_point
                objs.append(obj)
        DumbProfileRecalculator().recalculate(objs)
        return {"FINISHED"}


class Rotate90(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.rotate_90"
    bl_label = "Rotate 90"
    bl_options = {"REGISTER", "UNDO"}
    axis: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        return context.selected_objects

    def _execute(self, context):
        profile_objs = []
        layer2_objs = []
        for obj in context.selected_objects:
            element = tool.Ifc.get_entity(obj)
            usage = tool.Model.get_usage_type(element)
            if usage == "PROFILE":
                profile_objs.append(obj)
            elif usage == "LAYER2":
                layer2_objs.append(obj)
            if element.ConnectedTo or element.ConnectedFrom:
                ifcopenshell.api.geometry.disconnect_path(tool.Ifc.get(), element=element, connection_type="ATSTART")
                ifcopenshell.api.geometry.disconnect_path(tool.Ifc.get(), element=element, connection_type="ATEND")
                ifcopenshell.api.geometry.disconnect_path(tool.Ifc.get(), element=element, connection_type="ATPATH")
            rotate_matrix = Matrix.Rotation(pi / 2, 4, self.axis)
            obj.matrix_world @= rotate_matrix
        bpy.context.view_layer.update()
        DumbProfileRecalculator().recalculate(profile_objs)
        tool.Model.recalculate_walls(layer2_objs)
        return {"FINISHED"}


class PatchNonParametricMepSegment(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.patch_non_parametric_mep_segment"
    bl_label = "Set MEP segment Material Profile"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.active_object

    def _execute(self, context):
        bonsai.core.material.patch_non_parametric_mep_segment(
            tool.Ifc, tool.Material, tool.Profile, obj=context.active_object
        )
        bpy.ops.bim.enable_editing_extrusion_axis()
        bpy.ops.bim.edit_extrusion_axis()


class EnableEditingExtrusionAxis(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.enable_editing_extrusion_axis"
    bl_label = "Enable Editing Extrusion Axis"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.selected_objects

    def _execute(self, context):
        self.unit_scale = ifcopenshell.util.unit.calculate_unit_scale(tool.Ifc.get())
        obj = context.active_object

        # Commit any in-progress parametric (gizmo) draft on this object
        # before switching to axis-edit. Otherwise the in-memory draft
        # state is overwritten when the axis mesh is imported below,
        # silently discarding the user's pending dimension edits.
        if feature := tool.Parametric.is_object_editing(obj):
            tool.Parametric.commit_object_draft(obj, feature.finish_op)

        element = tool.Ifc.get_entity(obj)

        axis = ifcopenshell.util.representation.get_representation(element, "Model", "Axis", "GRAPH_VIEW")
        if axis:
            position = obj.matrix_world.copy()
            tool.Model.import_axis(axis.Items[0], obj=obj)
        else:
            body = ifcopenshell.util.representation.get_representation(element, "Model", "Body", "MODEL_VIEW")
            extrusion = tool.Model.get_extrusion(body)

            if extrusion.Position:
                position = Matrix(
                    ifcopenshell.util.placement.get_placement(extrusion.Position, should_return_si=True).tolist()
                )
            else:
                position = Matrix()

            direction = Vector(extrusion.ExtrudedDirection.DirectionRatios).normalized()
            tool.Model.import_axis((Vector((0, 0, 0)), direction * extrusion.Depth), obj=obj, position=position)

        bpy.ops.object.mode_set(mode="EDIT")
        ProfileDecorator.install(context, exit_edit_mode_callback=lambda: disable_editing_extrusion_axis(context))
        if not bpy.app.background:
            tool.Blender.set_viewport_tool("bim.cad_tool")
        return {"FINISHED"}


def disable_editing_extrusion_axis(context):
    ProfileDecorator.uninstall()
    bpy.ops.object.mode_set(mode="OBJECT")

    obj = context.active_object
    element = tool.Ifc.get_entity(obj)
    body = ifcopenshell.util.representation.get_representation(element, "Model", "Body", "MODEL_VIEW")

    bonsai.core.geometry.switch_representation(
        tool.Ifc,
        tool.Geometry,
        obj=obj,
        representation=body,
    )
    return {"FINISHED"}


class DisableEditingExtrusionAxis(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.disable_editing_extrusion_axis"
    bl_label = "Disable Editing Extrusion Axis"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.selected_objects

    def _execute(self, context):
        return disable_editing_extrusion_axis(context)


class EditExtrusionAxis(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.edit_extrusion_axis"
    bl_label = "Edit Extrusion Axis"
    bl_options = {"REGISTER", "UNDO"}

    def _execute(self, context):
        self.unit_scale = ifcopenshell.util.unit.calculate_unit_scale(tool.Ifc.get())
        ProfileDecorator.uninstall()
        bpy.ops.object.mode_set(mode="OBJECT")

        obj = context.active_object
        element = tool.Ifc.get_entity(obj)

        matrix = obj.matrix_world
        previous_z_axis = matrix.col[2].to_3d().normalized()

        start = matrix @ obj.data.vertices[0].co
        end = matrix @ obj.data.vertices[1].co
        depth = (end - start).length
        z_axis = (end - start).normalized()

        # if z-axis didn't changed we can just reuse the previous rotation
        if not tool.Cad.are_vectors_equal(previous_z_axis, z_axis):
            y_axis = Vector((0, 0, 1))
            # making sure z_axis != y_axis
            if z_axis == y_axis:
                y_axis = Vector((0, 1, 0))

            x_axis = y_axis.cross(z_axis).normalized()
            y_axis = z_axis.cross(x_axis).normalized()

            # update basises
            matrix.col[0].xyz = x_axis
            matrix.col[1].xyz = y_axis
            matrix.col[2].xyz = z_axis

        matrix.translation = start

        body = ifcopenshell.util.representation.get_representation(element, "Model", "Body", "MODEL_VIEW")
        bonsai.core.geometry.switch_representation(
            tool.Ifc,
            tool.Geometry,
            obj=obj,
            representation=body,
        )

        bpy.context.view_layer.update()

        joiner = DumbProfileJoiner()
        joiner.set_depth(obj, depth)
        return {"FINISHED"}


class DrawProfilesFromEdges(bpy.types.Operator, tool.Ifc.Operator):
    bl_idname = "bim.draw_profiles_from_edges"
    bl_label = "Add Profiles Along Edges"
    bl_description = (
        "Add elements of the active profile type along the edges of the active non-IFC mesh.\n"
        "Uses the selected edges, or all edges if none are selected"
    )
    bl_options = {"REGISTER", "UNDO"}

    reverse: bpy.props.BoolProperty(
        name="Reverse Direction",
        description="Draw each path from its other end. Swaps left and right cardinal points",
        default=False,
    )
    add_bends: bpy.props.BoolProperty(
        name="Add Bends",
        description=(
            "Add bend fittings at the corners of duct and pipe segments with circular or rectangular profiles, "
            "instead of mitred joints"
        ),
        default=True,
    )
    bend_radius: bpy.props.FloatProperty(
        name="Bend Inner Radius",
        description="Inner radius of the bends. 0 uses the profile size (a bend radius of 1.5 diameters)",
        default=0.0,
        min=0.0,
        subtype="DISTANCE",
    )
    bend_length: bpy.props.FloatProperty(
        name="Bend Straight Length",
        description="Length of the straight ends of the bends",
        default=0.0,
        min=0.0,
        subtype="DISTANCE",
    )

    if TYPE_CHECKING:
        reverse: bool
        add_bends: bool
        bend_radius: float
        bend_length: float

    @classmethod
    def poll(cls, context):
        if not is_edge_path_object(context.active_object):
            cls.poll_message_set("Select a non-IFC mesh with edges")
            return False
        return True

    def _execute(self, context):
        props = tool.Model.get_model_props()
        if not (relating_type_id := tool.Blender.get_enum_safe(props, "relating_type_id")):
            self.report({"ERROR"}, "No relating type selected")
            return {"CANCELLED"}
        relating_type = tool.Ifc.get().by_id(int(relating_type_id))
        if tool.Model.get_usage_type(relating_type) != "PROFILE":
            self.report({"ERROR"}, "The relating type must have a material profile set")
            return {"CANCELLED"}

        obj = context.active_object
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        has_selected_edges = any(e.select for e in obj.data.edges)
        chains = get_mesh_edge_chains(obj, selected_only=has_selected_edges)

        unit_scale = ifcopenshell.util.unit.calculate_unit_scale(tool.Ifc.get())
        profile = self.get_profile(relating_type)
        is_circular = bool(profile and profile.is_a("IfcCircleProfileDef"))
        is_flow_segment = relating_type.is_a("IfcFlowSegmentType")
        can_bend = (
            self.add_bends and is_flow_segment and profile and (is_circular or profile.is_a("IfcRectangleProfileDef"))
        )
        # A branch of a centred circular segment ends on the surface of the segment it joins.
        branch_offset = profile.Radius * unit_scale if is_circular and int(props.cardinal_point) == 5 else 0.0

        created: list[bpy.types.Object] = []
        self.skipped_bends = 0
        for chain in chains:
            points = list(chain.points)
            junction_ends = list(chain.junction_ends)
            if self.reverse:
                points.reverse()
                junction_ends.reverse()
            if branch_offset:
                for is_junction, i, j in ((junction_ends[0], 0, 1), (junction_ends[1], -1, -2)):
                    if is_junction and (points[j] - points[i]).length > branch_offset * 2:
                        points[i] = points[i] + (points[j] - points[i]).normalized() * branch_offset
            result = DumbProfileGenerator(relating_type).generate("POLYLINE", polyline_points=points)
            if not result:
                continue
            profiles, is_polyline_closed = result
            segment_objs = [p["obj"] for p in profiles]
            created.extend(segment_objs)
            if can_bend and len(segment_objs) > 1:
                created.extend(self.join_with_bends(segment_objs, is_polyline_closed, is_circular, profile, unit_scale))
            else:
                join_polyline_profiles(profiles, is_polyline_closed)

        if not created:
            self.report({"WARNING"}, "No elements were created")
            return {"CANCELLED"}
        for selected_obj in context.selected_objects:
            selected_obj.select_set(False)
        for new_obj in created:
            new_obj.select_set(True)
        context.view_layer.objects.active = created[-1]
        message = f"Created {len(created)} elements along {len(chains)} path(s)"
        if self.skipped_bends:
            message += f", {self.skipped_bends} corner(s) without a bend were mitred"
        self.report({"INFO"}, message)
        return {"FINISHED"}

    def get_profile(self, relating_type: ifcopenshell.entity_instance) -> Optional[ifcopenshell.entity_instance]:
        material = ifcopenshell.util.element.get_material(relating_type)
        if not material or not material.is_a("IfcMaterialProfileSet"):
            return None
        return material.CompositeProfile or material.MaterialProfiles[0].Profile

    def join_with_bends(
        self,
        segment_objs: list[bpy.types.Object],
        is_polyline_closed: bool,
        is_circular: bool,
        profile: ifcopenshell.entity_instance,
        unit_scale: float,
    ) -> list[bpy.types.Object]:
        """Join consecutive segments with bend fittings where possible, otherwise with mitres.

        :return: The created fittings.
        """
        # lazy import to avoid circular import errors
        from bonsai.bim.module.model.mep import MEPGenerator

        if self.bend_radius:
            radius = self.bend_radius
        elif is_circular:
            radius = profile.Radius * 2 * unit_scale
        else:
            radius = max(profile.XDim, profile.YDim) * unit_scale

        directions = [o.matrix_world.col[2].to_3d().normalized() for o in segment_objs]
        for segment_obj in segment_objs:
            MEPGenerator().setup_ports(segment_obj)

        fittings: list[bpy.types.Object] = []
        corners = list(zip(range(len(segment_objs) - 1), range(1, len(segment_objs))))
        if is_polyline_closed:
            corners.append((len(segment_objs) - 1, 0))
        for i, j in corners:
            obj1, obj2 = segment_objs[i], segment_objs[j]
            is_straight = directions[i].dot(directions[j]) > COLLINEAR_TOLERANCE
            # Circular segments are rolled around their axes by the bend to match each other,
            # rectangular ones only get a bend if their sides already match.
            if not is_straight:
                try:
                    bpy.ops.bim.mep_add_bend(
                        start_segment_id=tool.Ifc.get_entity(obj1).id(),
                        end_segment_id=tool.Ifc.get_entity(obj2).id(),
                        radius=radius,
                        start_length=self.bend_length,
                        end_length=self.bend_length,
                    )
                    fittings.append(bpy.context.active_object)
                    continue
                except Exception:  # The bend reports why it is not possible, fall back to a mitre.
                    pass
            if not is_straight:
                self.skipped_bends += 1
            DumbProfileJoiner().join_V(obj2, obj1)
            bpy.ops.bim.mep_connect_elements(
                obj1_guid=tool.Ifc.get_entity(obj1).GlobalId,
                obj2_guid=tool.Ifc.get_entity(obj2).GlobalId,
            )
        return fittings


class DrawPolylineProfile(bpy.types.Operator, PolylineOperator, tool.Ifc.Operator):
    bl_idname = "bim.draw_polyline_profile"
    bl_label = "Draw Polyline Profile"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.space_data.type == "VIEW_3D"

    def __init__(self, *args, **kwargs):
        bpy.types.Operator.__init__(self, *args, **kwargs)
        PolylineOperator.__init__(self)
        self.input_options = ["D", "A", "X", "Y", "Z"]
        self.input_ui = tool.Polyline.create_input_ui(input_options=self.input_options)
        self.relating_type = None
        props = tool.Model.get_model_props()
        relating_type_id = props.relating_type_id
        if relating_type_id:
            self.relating_type = tool.Ifc.get().by_id(int(relating_type_id))

    def create_profiles_from_polyline(self, context: bpy.types.Context) -> Union[set[str], None]:
        if not self.relating_type:
            return {"FINISHED"}

        model_props = tool.Model.get_model_props()

        profiles, is_polyline_closed = DumbProfileGenerator(self.relating_type).generate("POLYLINE")
        join_polyline_profiles(profiles, is_polyline_closed)

    def modal(self, context, event):
        return IfcStore.execute_ifc_operator(self, context, event, method="MODAL")

    def _modal(self, context, event):
        if not self.relating_type:
            self.report({"WARNING"}, "You need to select a profile type.")
            self.cleanup(context)
            return {"FINISHED"}

        PolylineDecorator.update(event, self.tool_state, self.input_ui, self.snapping_points[0])
        tool.Blender.update_viewport()

        self.handle_lock_axis(context, event)  # Must come before "PASS_TRHOUGH"

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            self.handle_mouse_move(context, event)
            return {"PASS_THROUGH"}

        self.handle_instructions(context)

        self.handle_mouse_move(context, event, should_round=True)

        self.choose_axis(event, z=True)

        self.choose_plane(event)

        self.handle_snap_selection(context, event)

        if (
            not self.tool_state.is_input_on
            and event.value == "RELEASE"
            and event.type in {"RET", "NUMPAD_ENTER", "RIGHTMOUSE"}
        ):
            self.create_profiles_from_polyline(context)
            self.tool_state.plane_method = None
            self.cleanup(context)
            return {"FINISHED"}

        self.handle_keyboard_input(context, event)
        self.handle_inserting_polyline(context, event)

        cancel = self.handle_cancelation(context, event)
        if cancel is not None:
            return cancel

        return {"RUNNING_MODAL"}

    def invoke(self, context, event):
        return IfcStore.execute_ifc_operator(self, context, event, method="INVOKE")

    def _invoke(self, context, event):
        super().invoke(context, event)
        ProductDecorator.install(context)
        self.tool_state.use_default_container = False
        self.tool_state.plane_method = None
        return {"RUNNING_MODAL"}
