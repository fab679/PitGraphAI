"""
Graph visualization module for PitGraph AI.

This module provides functions to create interactive visualizations of race graphs
using neo4j-viz library with GDS integration.
"""

import logging
from typing import Optional, Dict, Any, List
from graphdatascience import GraphDataScience
from neo4j_viz.gds import from_gds
from neo4j_viz.gds import ColorSpace

logger = logging.getLogger(__name__)


def create_race_flow_visualization(
    gds: GraphDataScience,
    graph_name: str = "race_graph",
    max_nodes: int = 10000,
    node_properties: Optional[List[str]] = None,
    use_db_properties: bool = True
) -> Any:
    """
    Create race flow visualization colored by lap times and sized by position.
    
    This visualization shows the progression of the race with lap times
    represented by color (fast = green, slow = red) and position by size
    (leaders = larger nodes).
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the GDS projection to visualize
        max_nodes: Maximum number of nodes to include (for performance)
        node_properties: List of node properties to include in visualization
        
    Returns:
        VisualGraph object ready for rendering
        
    Raises:
        ValueError: If graph projection doesn't exist
        
    Example:
        >>> with get_gds_client() as gds:
        ...     VG = create_race_flow_visualization(gds, "race_graph")
        ...     html = VG.render(width="100%", height="800px")
    """
    if node_properties is None:
        node_properties = ["lap_seconds", "position", "lap_number", "car_number"]
    
    logger.info(f"Creating race flow visualization from graph '{graph_name}'")
    
    try:
        # Get the graph object from GDS
        G = gds.graph.get(graph_name)
        
        # Define database properties to fetch
        # Note: Don't include properties already in GDS projection (lap_seconds, lap_number, lap_delta, tire_age)
        # Only fetch properties that are NOT in the projection
        db_props = ["position", "car_number"] if use_db_properties else []
        
        # Import graph from GDS projection with database properties
        VG = from_gds(
            gds,
            G,
            db_node_properties=db_props,  # List of properties from Neo4j database (non-duplicates)
            max_node_count=max_nodes
        )
        
        logger.info(f"Imported graph with {len(VG.nodes)} nodes")
        
        # Check what properties are available
        if VG.nodes and VG.nodes[0].properties:
            sample_props = list(VG.nodes[0].properties.keys())
            logger.info(f"Sample node properties: {sample_props}")
        
        # Try to color by lap time if available
        try:
            VG.color_nodes(
                property="lap_seconds",
                colors=["#00FF00", "#FFFF00", "#FF0000"],  # Green -> Yellow -> Red
                color_space=ColorSpace.CONTINUOUS
            )
            logger.info("Applied lap_seconds coloring")
        except Exception as e:
            logger.warning(f"Could not color by lap_seconds: {e}")
        
        # Try to size by position if available
        try:
            VG.resize_nodes(
                property="position",
                node_radius_min_max=(10, 30)
            )
            logger.info("Applied position sizing")
        except Exception as e:
            logger.warning(f"Could not size by position: {e}")
        
        logger.info(f"Race flow visualization created with {len(VG.nodes)} nodes")
        return VG
        
    except Exception as e:
        logger.error(f"Failed to create race flow visualization: {e}", exc_info=True)
        raise


def create_community_visualization(
    gds: GraphDataScience,
    graph_name: str = "race_graph",
    max_nodes: int = 10000,
    node_properties: Optional[List[str]] = None,
    use_db_properties: bool = True
) -> Any:
    """
    Create community visualization colored by Louvain communities and sized by centrality.
    
    This visualization shows performance clusters identified by the Louvain algorithm,
    with node size representing betweenness centrality (influence in race progression).
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the GDS projection to visualize
        max_nodes: Maximum number of nodes to include (for performance)
        node_properties: List of node properties to include in visualization
        
    Returns:
        VisualGraph object ready for rendering
        
    Raises:
        ValueError: If graph projection doesn't exist or missing required properties
        
    Example:
        >>> with get_gds_client() as gds:
        ...     VG = create_community_visualization(gds, "race_graph")
        ...     html = VG.render(width="100%", height="800px")
    """
    if node_properties is None:
        node_properties = ["community", "centrality", "lap_number", "car_number"]
    
    logger.info(f"Creating community visualization from graph '{graph_name}'")
    
    try:
        # Get the graph object from GDS
        G = gds.graph.get(graph_name)
        
        # Define database properties to fetch
        # Note: Don't include properties already in GDS projection (lap_seconds, lap_number)
        db_props = ["car_number"] if use_db_properties else []
        
        # Import graph from GDS projection with database properties
        VG = from_gds(
            gds,
            G,
            db_node_properties=db_props,  # List of properties from Neo4j database (non-duplicates)
            max_node_count=max_nodes
        )
        
        logger.info(f"Imported graph with {len(VG.nodes)} nodes")
        
        # Try to color by community if available (from GDS algorithms)
        try:
            VG.color_nodes(
                property="community",
                colors=["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A", "#98D8C8", 
                       "#F7DC6F", "#BB8FCE", "#85C1E2", "#F8B739", "#52BE80"],
                color_space=ColorSpace.DISCRETE
            )
            logger.info("Applied community coloring")
        except Exception as e:
            logger.warning(f"Could not color by community: {e}")
        
        # Try to size by centrality if available (from GDS algorithms)
        try:
            VG.resize_nodes(
                property="centrality",
                node_radius_min_max=(5, 30)
            )
            logger.info("Applied centrality sizing")
        except Exception as e:
            logger.warning(f"Could not size by centrality: {e}")
        
        logger.info(f"Community visualization created with {len(VG.nodes)} nodes")
        return VG
        
    except Exception as e:
        logger.error(f"Failed to create community visualization: {e}", exc_info=True)
        raise


def create_pit_strategy_visualization(
    gds: GraphDataScience,
    graph_name: str = "race_graph",
    max_nodes: int = 10000,
    node_properties: Optional[List[str]] = None,
    car_number: Optional[int] = None,
    use_db_properties: bool = True
) -> Any:
    """
    Create pit strategy visualization colored by post-pit performance gain.
    
    This visualization highlights pit stop effectiveness by coloring nodes based on
    performance improvement after pitting (green = beneficial, red = costly).
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the GDS projection to visualize
        max_nodes: Maximum number of nodes to include (for performance)
        node_properties: List of node properties to include in visualization
        car_number: Optional car number to filter visualization to single car
        
    Returns:
        VisualGraph object ready for rendering
        
    Raises:
        ValueError: If graph projection doesn't exist
        
    Example:
        >>> with get_gds_client() as gds:
        ...     VG = create_pit_strategy_visualization(gds, "race_graph", car_number=72)
        ...     html = VG.render(width="100%", height="800px")
    """
    if node_properties is None:
        node_properties = ["post_pit_gain", "lap_number", "car_number", "lap_seconds"]
    
    logger.info(f"Creating pit strategy visualization from graph '{graph_name}'")
    
    try:
        # Get the graph object from GDS
        G = gds.graph.get(graph_name)
        
        # Define database properties to fetch
        # Note: Don't include properties already in GDS projection (lap_seconds, lap_number)
        db_props = ["post_pit_gain", "car_number", "position"] if use_db_properties else []
        
        # Import graph from GDS projection with database properties
        VG = from_gds(
            gds,
            G,
            db_node_properties=db_props,  # List of properties from Neo4j database (non-duplicates)
            max_node_count=max_nodes
        )
        
        logger.info(f"Imported graph with {len(VG.nodes)} nodes")
        
        # Filter to specific car if requested
        if car_number is not None:
            logger.info(f"Filtering visualization to car {car_number}")
            nodes_to_keep = [
                node for node in VG.nodes 
                if node.properties.get("car_number") == car_number
            ]
            VG.nodes = nodes_to_keep
            logger.info(f"Filtered to {len(VG.nodes)} nodes for car {car_number}")
        
        # Try to color by post-pit gain if available
        try:
            # Handle nodes without post_pit_gain by setting default
            for node in VG.nodes:
                if "post_pit_gain" not in node.properties or node.properties["post_pit_gain"] is None:
                    node.properties["post_pit_gain"] = 0.0
            
            VG.color_nodes(
                property="post_pit_gain",
                colors=["#FF0000", "#FFFF00", "#00FF00"],  # Red -> Yellow -> Green
                color_space=ColorSpace.CONTINUOUS
            )
            logger.info("Applied post_pit_gain coloring")
        except Exception as e:
            logger.warning(f"Could not color by post_pit_gain: {e}")
        
        # Fixed size for clarity
        for node in VG.nodes:
            node.size = 15
        
        logger.info(f"Pit strategy visualization created with {len(VG.nodes)} nodes")
        return VG
        
    except Exception as e:
        logger.error(f"Failed to create pit strategy visualization: {e}", exc_info=True)
        raise


def sample_large_graph(
    gds: GraphDataScience,
    graph_name: str,
    max_nodes: int = 10000,
    sampling_ratio: Optional[float] = None
) -> Any:
    """
    Sample a large graph to reduce node count for visualization performance.
    
    Uses random walk with restart (RWR) sampling to create a representative
    subgraph when the original graph exceeds the maximum node count.
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the GDS projection to sample
        max_nodes: Maximum number of nodes desired
        sampling_ratio: Optional explicit sampling ratio (0.0-1.0)
        
    Returns:
        Graph object (either original or sampled)
        
    Raises:
        ValueError: If graph doesn't exist or sampling fails
        
    Example:
        >>> with get_gds_client() as gds:
        ...     G = sample_large_graph(gds, "race_graph", max_nodes=5000)
        ...     VG = from_gds(gds, G)
    """
    logger.info(f"Sampling graph '{graph_name}' to max {max_nodes} nodes")
    
    try:
        # Get graph object
        G = gds.graph.get(graph_name)
        
        # Get graph info
        graph_info = gds.graph.list(graph_name)
        if graph_info.empty:
            raise ValueError(f"Graph '{graph_name}' does not exist")
        
        node_count = int(graph_info.iloc[0]["nodeCount"])
        
        if node_count <= max_nodes:
            logger.info(f"Graph has {node_count} nodes, no sampling needed")
            return G
        
        # Calculate sampling ratio if not provided
        if sampling_ratio is None:
            sampling_ratio = max_nodes / node_count
        
        sampled_name = f"{graph_name}_sampled"
        
        # Drop existing sampled graph if it exists
        gds.graph.drop(sampled_name, if_exists=True)
        
        # Sample using random walk with restart
        logger.info(f"Sampling with ratio {sampling_ratio:.3f}")
        gds.graph.sample.rwr(
            sampled_name,
            graph_name,
            samplingRatio=sampling_ratio,
            randomSeed=42
        )
        
        sampled_info = gds.graph.list(sampled_name)
        sampled_count = int(sampled_info.iloc[0]["nodeCount"])
        logger.info(f"Sampled graph created with {sampled_count} nodes")
        
        # Return the sampled graph object
        return gds.graph.get(sampled_name)
        
    except Exception as e:
        logger.error(f"Failed to sample graph: {e}", exc_info=True)
        raise



def customize_node_colors(
    VG: Any,
    property: str,
    colors: Optional[List[str]] = None,
    color_space: ColorSpace = ColorSpace.DISCRETE,
    override: bool = True
) -> Any:
    """
    Customize node colors by a specific property.
    
    Applies color mapping to nodes based on a property value. Supports both
    discrete (categorical) and continuous (numerical) color spaces.
    
    Args:
        VG: VisualGraph object to customize
        property: Node property to use for coloring
        colors: List of color values (hex strings or RGB tuples)
        color_space: ColorSpace.DISCRETE or ColorSpace.CONTINUOUS
        override: Whether to override existing colors
        
    Returns:
        Modified VisualGraph object
        
    Example:
        >>> VG = customize_node_colors(VG, "community", color_space=ColorSpace.DISCRETE)
        >>> VG = customize_node_colors(VG, "lap_seconds", 
        ...     colors=["#00FF00", "#FF0000"], 
        ...     color_space=ColorSpace.CONTINUOUS)
    """
    if colors is None:
        # Default color palettes
        if color_space == ColorSpace.DISCRETE:
            colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A", "#98D8C8"]
        else:
            colors = ["#00FF00", "#FFFF00", "#FF0000"]  # Green -> Yellow -> Red
    
    logger.info(f"Customizing node colors by property '{property}' ({color_space.name})")
    
    try:
        # Check if any nodes have the property with valid values
        has_valid_property = False
        for node in VG.nodes:
            if hasattr(node, 'properties') and property in node.properties:
                value = node.properties[property]
                if value is not None and not (isinstance(value, float) and value != value):  # Check for NaN
                    has_valid_property = True
                    break
        
        if not has_valid_property:
            logger.warning(f"Property '{property}' not found or has no valid values on any nodes. Skipping coloring.")
            return VG
        
        VG.color_nodes(
            property=property,
            colors=colors,
            color_space=color_space,
            override=override
        )
        return VG
    except ValueError as e:
        if "empty" in str(e).lower():
            logger.warning(f"Property '{property}' has no valid values for coloring. Skipping coloring.")
            return VG
        else:
            logger.error(f"Failed to customize node colors: {e}", exc_info=True)
            raise
    except Exception as e:
        logger.error(f"Failed to customize node colors: {e}", exc_info=True)
        raise


def customize_node_sizes(
    VG: Any,
    property: str,
    min_radius: int = 5,
    max_radius: int = 30
) -> Any:
    """
    Customize node sizes by a specific property.
    
    Scales node sizes based on property values, mapping the property range
    to the specified radius range.
    
    Args:
        VG: VisualGraph object to customize
        property: Node property to use for sizing
        min_radius: Minimum node radius in pixels
        max_radius: Maximum node radius in pixels
        
    Returns:
        Modified VisualGraph object
        
    Example:
        >>> VG = customize_node_sizes(VG, "centrality", min_radius=5, max_radius=30)
        >>> VG = customize_node_sizes(VG, "pagerank", min_radius=10, max_radius=25)
    """
    logger.info(f"Customizing node sizes by property '{property}' ({min_radius}-{max_radius}px)")
    
    try:
        # Check if any nodes have the property with valid values
        has_valid_property = False
        for node in VG.nodes:
            if hasattr(node, 'properties') and property in node.properties:
                value = node.properties[property]
                if value is not None and not (isinstance(value, float) and value != value):  # Check for NaN
                    has_valid_property = True
                    break
        
        if not has_valid_property:
            logger.warning(f"Property '{property}' not found or has no valid values on any nodes. Skipping resize.")
            return VG
        
        VG.resize_nodes(
            property=property,
            node_radius_min_max=(min_radius, max_radius)
        )
        return VG
    except ValueError as e:
        if "empty" in str(e).lower():
            logger.warning(f"Property '{property}' has no valid values for sizing. Skipping resize.")
            return VG
        else:
            logger.error(f"Failed to customize node sizes: {e}", exc_info=True)
            raise
    except Exception as e:
        logger.error(f"Failed to customize node sizes: {e}", exc_info=True)
        raise


def highlight_pit_stops(
    VG: Any,
    color: str = "#FF0000",
    size: int = 25
) -> Any:
    """
    Highlight PitStop nodes with distinctive color and size.
    
    Identifies nodes with the PitStop label and applies special styling
    to make them stand out in the visualization.
    
    Args:
        VG: VisualGraph object to customize
        color: Color for pit stop nodes (hex string)
        size: Size for pit stop nodes in pixels
        
    Returns:
        Modified VisualGraph object
        
    Example:
        >>> VG = highlight_pit_stops(VG, color="#FF0000", size=25)
    """
    logger.info(f"Highlighting PitStop nodes with color {color} and size {size}px")
    
    try:
        pit_stop_count = 0
        for node in VG.nodes:
            # Check if node has PitStop label
            if node.labels and "PitStop" in node.labels:
                node.color = color
                node.size = size
                pit_stop_count += 1
        
        logger.info(f"Highlighted {pit_stop_count} PitStop nodes")
        return VG
        
    except Exception as e:
        logger.error(f"Failed to highlight pit stops: {e}", exc_info=True)
        raise


def customize_node_captions(
    VG: Any,
    property: str,
    caption_size: int = 12,
    show_caption: bool = True
) -> Any:
    """
    Customize node captions to display a specific property.
    
    Sets the caption text for nodes to display the value of a specified property.
    Useful for showing lap numbers, car numbers, or other identifying information.
    
    Args:
        VG: VisualGraph object to customize
        property: Node property to display as caption
        caption_size: Font size for captions in pixels
        show_caption: Whether to show captions
        
    Returns:
        Modified VisualGraph object
        
    Example:
        >>> VG = customize_node_captions(VG, "lap_number", caption_size=12)
        >>> VG = customize_node_captions(VG, "car_number", caption_size=14)
    """
    logger.info(f"Customizing node captions to show property '{property}'")
    
    try:
        for node in VG.nodes:
            if property in node.properties:
                value = node.properties[property]
                node.caption = str(value)
                node.caption_size = caption_size
            
            # Hide caption if requested
            if not show_caption:
                node.caption = ""
        
        return VG
        
    except Exception as e:
        logger.error(f"Failed to customize node captions: {e}", exc_info=True)
        raise


def apply_custom_styling(
    VG: Any,
    node_styles: Optional[Dict[int, Dict[str, Any]]] = None,
    relationship_styles: Optional[Dict[str, Dict[str, Any]]] = None
) -> Any:
    """
    Apply custom styling to specific nodes and relationships.
    
    Allows fine-grained control over individual node and relationship styling
    by providing dictionaries mapping node IDs or relationship types to style properties.
    
    Args:
        VG: VisualGraph object to customize
        node_styles: Dictionary mapping node IDs to style properties
            Example: {42: {"color": "#FF0000", "size": 30, "caption": "Leader"}}
        relationship_styles: Dictionary mapping relationship types to style properties
            Example: {"MADE_PITSTOP": {"caption": "PIT", "caption_size": 15}}
        
    Returns:
        Modified VisualGraph object
        
    Example:
        >>> node_styles = {42: {"color": "#FF0000", "size": 30}}
        >>> rel_styles = {"MADE_PITSTOP": {"caption": "PIT"}}
        >>> VG = apply_custom_styling(VG, node_styles, rel_styles)
    """
    logger.info("Applying custom styling to nodes and relationships")
    
    try:
        # Apply node styles
        if node_styles:
            for node in VG.nodes:
                if node.id in node_styles:
                    styles = node_styles[node.id]
                    for key, value in styles.items():
                        setattr(node, key, value)
            logger.info(f"Applied custom styles to {len(node_styles)} nodes")
        
        # Apply relationship styles
        if relationship_styles:
            styled_count = 0
            for rel in VG.relationships:
                if rel.type in relationship_styles:
                    styles = relationship_styles[rel.type]
                    for key, value in styles.items():
                        setattr(rel, key, value)
                    styled_count += 1
            logger.info(f"Applied custom styles to {styled_count} relationships")
        
        return VG
        
    except Exception as e:
        logger.error(f"Failed to apply custom styling: {e}", exc_info=True)
        raise



from neo4j_viz import Layout, Renderer, ForceDirectedLayoutOptions, HierarchicalLayoutOptions, Direction, Packing
import os
from pathlib import Path


def render_visualization(
    VG: Any,
    width: str = "100%",
    height: str = "800px",
    layout: Layout = Layout.FORCE_DIRECTED,
    renderer: Renderer = Renderer.CANVAS,
    layout_options: Optional[Any] = None,
    max_allowed_nodes: int = 10000,
    show_hover_tooltip: bool = True
) -> Any:
    """
    Render visualization with specified layout and renderer.
    
    Configures and renders the graph visualization with customizable layout
    algorithms and rendering engines. Supports force-directed, hierarchical,
    and coordinate-based layouts.
    
    Args:
        VG: VisualGraph object to render
        width: Width of visualization (CSS value)
        height: Height of visualization (CSS value)
        layout: Layout algorithm (FORCE_DIRECTED, HIERARCHICAL, COORDINATE)
        renderer: Rendering engine (CANVAS or WEB_GL)
        layout_options: Optional layout-specific configuration
        max_allowed_nodes: Maximum nodes to render (safety limit)
        show_hover_tooltip: Whether to show tooltips on hover
        
    Returns:
        HTML string containing the rendered visualization
        
    Raises:
        ValueError: If node count exceeds max_allowed_nodes
        
    Example:
        >>> html = render_visualization(VG, width="100%", height="800px")
        >>> html = render_visualization(VG, layout=Layout.HIERARCHICAL, 
        ...     renderer=Renderer.WEB_GL)
    """
    logger.info(f"Rendering visualization with {layout.name} layout and {renderer.name} renderer")
    
    try:
        # Check node count
        node_count = len(VG.nodes)
        if node_count > max_allowed_nodes:
            raise ValueError(
                f"Graph has {node_count} nodes, exceeds maximum of {max_allowed_nodes}. "
                f"Use sampling to reduce node count."
            )
        
        # Use default layout options if not provided
        if layout_options is None:
            if layout == Layout.FORCE_DIRECTED:
                layout_options = ForceDirectedLayoutOptions(
                    gravity=0.05,
                    simulationStopVelocity=0.01
                )
            elif layout == Layout.HIERARCHICAL:
                layout_options = HierarchicalLayoutOptions(
                    direction=Direction.DOWN,
                    packaging=Packing.BIN
                )
        
        # Render the visualization
        html = VG.render(
            width=width,
            height=height,
            layout=layout,
            layout_options=layout_options,
            renderer=renderer,
            max_allowed_nodes=max_allowed_nodes,
            show_hover_tooltip=show_hover_tooltip
        )
        
        logger.info(f"Visualization rendered successfully ({node_count} nodes)")
        return html
        
    except Exception as e:
        logger.error(f"Failed to render visualization: {e}", exc_info=True)
        raise


def configure_force_directed_layout(
    gravity: Optional[float] = None,
    simulation_stop_velocity: Optional[float] = None
) -> ForceDirectedLayoutOptions:
    """
    Configure force-directed layout parameters.
    
    Creates a ForceDirectedLayoutOptions object with custom parameters for the
    force-directed layout algorithm. Useful for fine-tuning visualization appearance.
    
    Args:
        gravity: Gravity strength for the layout (optional)
        simulation_stop_velocity: Velocity threshold to stop simulation (optional)
        
    Returns:
        ForceDirectedLayoutOptions object
        
    Example:
        >>> options = configure_force_directed_layout(gravity=0.1)
        >>> html = render_visualization(VG, layout_options=options)
    """
    logger.info(f"Configuring force-directed layout: gravity={gravity}, "
                f"simulation_stop_velocity={simulation_stop_velocity}")
    
    return ForceDirectedLayoutOptions(
        gravity=gravity,
        simulationStopVelocity=simulation_stop_velocity
    )


def configure_hierarchical_layout(
    direction: Optional[Direction] = None,
    packaging: Optional[Packing] = None
) -> HierarchicalLayoutOptions:
    """
    Configure hierarchical layout parameters.
    
    Creates a HierarchicalLayoutOptions object for time-based or hierarchical
    graph layouts. Useful for visualizing sequential race progression.
    
    Args:
        direction: Layout direction (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
        packaging: Packing method (Packing.BIN or Packing.STACK)
        
    Returns:
        HierarchicalLayoutOptions object
        
    Example:
        >>> from neo4j_viz import Direction, Packing
        >>> options = configure_hierarchical_layout(direction=Direction.LEFT, packaging=Packing.BIN)
        >>> html = render_visualization(VG, layout=Layout.HIERARCHICAL, layout_options=options)
    """
    logger.info(f"Configuring hierarchical layout: direction={direction}, "
                f"packaging={packaging}")
    
    return HierarchicalLayoutOptions(
        direction=direction,
        packaging=packaging
    )


def export_visualization(
    html: Any,
    filename: str,
    output_dir: str = "visualizations"
) -> str:
    """
    Export visualization to HTML file.
    
    Saves the rendered visualization as a standalone HTML file that can be
    opened in a web browser or shared with others.
    
    Args:
        html: Rendered HTML from VG.render() or render_visualization()
        filename: Name of output file (without .html extension)
        output_dir: Directory to save visualization files
        
    Returns:
        Full path to the saved HTML file
        
    Raises:
        IOError: If file cannot be written
        
    Example:
        >>> html = render_visualization(VG)
        >>> path = export_visualization(html, "race_flow_analysis")
        >>> print(f"Visualization saved to {path}")
    """
    logger.info(f"Exporting visualization to {filename}.html")
    
    try:
        # Create output directory if it doesn't exist
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Ensure filename has .html extension
        if not filename.endswith(".html"):
            filename = f"{filename}.html"
        
        # Full file path
        file_path = output_path / filename
        
        # Write HTML to file
        with open(file_path, "w", encoding="utf-8") as f:
            # Extract HTML data if it's a render result object
            html_content = html.data if hasattr(html, 'data') else html
            f.write(html_content)
        
        logger.info(f"Visualization exported successfully to {file_path}")
        return str(file_path)
        
    except Exception as e:
        logger.error(f"Failed to export visualization: {e}", exc_info=True)
        raise


def create_and_export_visualization(
    gds: GraphDataScience,
    graph_name: str,
    viz_type: str = "race_flow",
    filename: Optional[str] = None,
    output_dir: str = "visualizations",
    max_nodes: int = 10000,
    **kwargs
) -> str:
    """
    Create and export a visualization in one step.
    
    Convenience function that creates a visualization of the specified type
    and immediately exports it to an HTML file.
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the GDS projection to visualize
        viz_type: Type of visualization ("race_flow", "community", "pit_strategy")
        filename: Optional output filename (auto-generated if not provided)
        output_dir: Directory to save visualization files
        max_nodes: Maximum number of nodes to include
        **kwargs: Additional arguments passed to visualization function
        
    Returns:
        Full path to the saved HTML file
        
    Raises:
        ValueError: If viz_type is not recognized
        
    Example:
        >>> with get_gds_client() as gds:
        ...     path = create_and_export_visualization(
        ...         gds, "race_graph", viz_type="community", filename="communities"
        ...     )
    """
    logger.info(f"Creating and exporting {viz_type} visualization")
    
    try:
        # Create visualization based on type
        if viz_type == "race_flow":
            VG = create_race_flow_visualization(gds, graph_name, max_nodes, **kwargs)
            default_filename = f"{graph_name}_race_flow"
        elif viz_type == "community":
            VG = create_community_visualization(gds, graph_name, max_nodes, **kwargs)
            default_filename = f"{graph_name}_community"
        elif viz_type == "pit_strategy":
            VG = create_pit_strategy_visualization(gds, graph_name, max_nodes, **kwargs)
            default_filename = f"{graph_name}_pit_strategy"
        else:
            raise ValueError(f"Unknown visualization type: {viz_type}")
        
        # Use provided filename or default
        if filename is None:
            filename = default_filename
        
        # Render visualization
        html = render_visualization(VG)
        
        # Export to file
        file_path = export_visualization(html, filename, output_dir)
        
        return file_path
        
    except Exception as e:
        logger.error(f"Failed to create and export visualization: {e}", exc_info=True)
        raise
